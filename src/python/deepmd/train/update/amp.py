# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training autocast schedule and loss scaling."""

from __future__ import (
    annotations,
)

import warnings
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.config.precision import (
    AmpSchedule,
)
from deepmd.execution.runtime.precision import (
    amp_device_error,
    precision_scope,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )
    from contextlib import (
        AbstractContextManager,
    )


# Bounded growth keeps scaled gradients and the reciprocal multiplier well
# inside the FP32 exponent range, including when the pullback normalizes seeds.
_MAX_LOSS_SCALE = float(2**20)


class TrainingAmpPolicy:
    """Resolve the active training precision from an absolute step number."""

    def __init__(self, spec: str | None, device: torch.device) -> None:
        self._schedule = AmpSchedule.parse(spec)
        self._device = device
        self.cutoff_step = 0
        self.dtype: torch.dtype | None = None
        self.scaler: torch.amp.GradScaler | None = None
        self._amplifies_gradients = False
        self._status: torch.Tensor | None = None
        self._skip: torch.Tensor | None = None
        self._decision_ready: torch.cuda.Event | None = None
        mode = self._schedule.mode
        if mode is None:
            return
        if device.type != "cuda":
            warnings.warn(
                "training.enable_amp requires CUDA. Training uses full precision.",
                stacklevel=2,
            )
            self.dtype = torch.float32
            return
        self.dtype = torch.bfloat16 if mode == "bf16" else torch.float16
        if error := amp_device_error(self.dtype, device):
            raise ValueError(f"training.enable_amp: {error}")

    def bind_steps(self, num_steps: int) -> None:
        """Bind the cutoff to the synchronized training length."""
        if self.dtype in (torch.bfloat16, torch.float16):
            self.cutoff_step = self._schedule.cutoff_step(num_steps)

    def set_step(self, step: int) -> None:
        """Select the initial or final precision on a monotonically increasing schedule."""
        if self.dtype is not None and step >= self.cutoff_step:
            self.dtype = torch.float32
        if self.dtype is torch.float16:
            if self.scaler is None:
                self.scaler = torch.amp.GradScaler("cuda")
                # A peer may use FP16 on a step with no local scaled loss.
                self.scaler._lazy_init_scale_growth_tracker(self._device)
        else:
            self.scaler = None

    def restore(self, state: dict[str, Any] | None) -> None:
        """Restore the scale only when the resumed step uses FP16."""
        if state is not None and self.scaler is not None:
            scale = self._bounded_scale(state["scale"])
            self.scaler.load_state_dict({**state, "scale": scale})
            self._amplifies_gradients = scale < 1.0

    def device_scale(self) -> torch.Tensor:
        """Read the scale after GradScaler has initialized it on the loss device."""
        assert self.scaler is not None
        return self.scaler._check_scale_growth_tracker("unscale")[0]

    @torch.no_grad()
    def unscale_(self, parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
        """Unscale the active gradients and return the device overflow flag.

        The loss and its gradients reside on one device. Gradients can have
        different dtypes, each of which needs a separate multi-tensor launch.
        The check precedes optimizer entry because even a suppressed fused
        Adam update can allocate moment and clock tensors.
        """
        scale = self.device_scale()
        inverse = scale.double().reciprocal().float()
        overflow = torch.zeros_like(scale)
        groups: dict[torch.dtype, list[torch.Tensor]] = {}
        for param in parameters:
            if param.grad is not None and param.grad.numel():
                groups.setdefault(param.grad.dtype, []).append(param.grad)
        for gradients in groups.values():
            torch._amp_foreach_non_finite_check_and_unscale_(
                gradients, overflow, inverse
            )
        # The AMP kernel checks inputs before multiplying by the reciprocal.
        # Only a scale below one can overflow an otherwise finite gradient.
        if self._amplifies_gradients and groups:
            peaks = [
                peak
                for gradients in groups.values()
                for peak in torch._foreach_norm(gradients, float("inf"))
            ]
            if (overflow == 0) & ~torch.isfinite(torch.stack(peaks)).all():
                raise FloatingPointError("Non-finite gradient after FP16 unscaling")
        return overflow

    def record_overflow(self, overflow: torch.Tensor) -> torch.Tensor:
        """Advance the scale once and publish the decision for optimizer replay."""
        scaler = self.scaler
        assert scaler is not None
        if self._status is None:
            self._status = torch.empty(
                2, device="cpu", dtype=torch.float32, pin_memory=True
            )
            self._skip = torch.empty((), device=overflow.device, dtype=torch.bool)
            self._decision_ready = torch.cuda.Event()
        assert self._skip is not None and self._decision_ready is not None
        scale, growth = scaler._check_scale_growth_tracker("update")
        # Replay requires a stable predicate address across steps.
        self._skip.copy_(overflow)
        torch._amp_update_scale_(
            scale,
            growth,
            overflow.float(),
            scaler.get_growth_factor(),
            scaler.get_backoff_factor(),
            scaler.get_growth_interval(),
        )
        scale.clamp_max_(_MAX_LOSS_SCALE)
        self._status.copy_(torch.stack((self._skip, scale)), non_blocking=True)
        self._decision_ready.record(torch.cuda.current_stream(overflow.device))
        return self._skip

    def finish_update(self) -> bool:
        """Read the overflow decision and validate the resulting scale together."""
        assert self._decision_ready is not None and self._status is not None
        self._decision_ready.synchronize()
        skip, scale = self._status.tolist()
        self._amplifies_gradients = self._bounded_scale(scale) < 1.0
        return not skip

    @staticmethod
    def _bounded_scale(value: float) -> float:
        limits = torch.finfo(torch.float32)
        if not limits.tiny <= value <= limits.max:
            raise FloatingPointError(f"Invalid FP16 loss scale {value}")
        return min(value, _MAX_LOSS_SCALE)

    def applied(self) -> AbstractContextManager:
        """Expose the current precision through the training forward and pullback."""
        return precision_scope(self.dtype)
