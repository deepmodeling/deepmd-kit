# SPDX-License-Identifier: LGPL-3.0-or-later
"""FP16 scaling and overflow decisions for local and distributed training."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )


# Bounded growth keeps scaled gradients and the reciprocal multiplier well
# inside the FP32 exponent range, including when the pullback normalizes seeds.
_MAX_LOSS_SCALE = float(2**20)


class LossScaler(torch.amp.GradScaler):
    """Track FP16 scaling across all tasks, including ranks without a local loss."""

    def __init__(self, device: torch.device) -> None:
        super().__init__("cuda")
        self._lazy_init_scale_growth_tracker(device)
        self.amplifies_gradients = False
        self._status: torch.Tensor | None = None
        self._skip: torch.Tensor | None = None
        self._decision_ready: torch.cuda.Event | None = None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Bound the restored multiplier before modifying the live state."""
        scale = self._bounded_scale(state_dict["scale"])
        super().load_state_dict({**state_dict, "scale": scale})
        self.amplifies_gradients = scale < 1.0

    def device_scale(self) -> torch.Tensor:
        """Read the scale after GradScaler has initialized it on the loss device."""
        return self._check_scale_growth_tracker("unscale")[0]

    @torch.no_grad()
    def unscale_gradients_(
        self, parameters: Iterable[torch.nn.Parameter]
    ) -> torch.Tensor:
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
        if self.amplifies_gradients and groups:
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
        if self._status is None:
            self._status = torch.empty(
                2, device="cpu", dtype=torch.float32, pin_memory=True
            )
            self._skip = torch.empty((), device=overflow.device, dtype=torch.bool)
            self._decision_ready = torch.cuda.Event()
        assert self._skip is not None and self._decision_ready is not None
        scale, growth = self._check_scale_growth_tracker("update")
        # Replay requires a stable predicate address across steps.
        self._skip.copy_(overflow)
        torch._amp_update_scale_(
            scale,
            growth,
            overflow.float(),
            self.get_growth_factor(),
            self.get_backoff_factor(),
            self.get_growth_interval(),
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
        self.amplifies_gradients = self._bounded_scale(scale) < 1.0
        return not skip

    @staticmethod
    def _bounded_scale(value: float) -> float:
        limits = torch.finfo(torch.float32)
        if not limits.tiny <= value <= limits.max:
            raise FloatingPointError(f"Invalid FP16 loss scale {value}")
        return min(value, _MAX_LOSS_SCALE)
