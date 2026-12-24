# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training precision selection and descriptor autocast boundaries."""

from __future__ import (
    annotations,
)

import warnings
from contextlib import (
    contextmanager,
    nullcontext,
)
from contextvars import (
    ContextVar,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.train.amp import (
    AmpSchedule,
)
from deepmd.pt_expt.kernels.utils import (
    hvp_method,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from contextlib import (
        AbstractContextManager,
    )


# None leaves the model in control. Explicit FP32 overrides a BF16 descriptor.
_training_dtype: ContextVar[torch.dtype | None] = ContextVar(
    "training_dtype", default=None
)


@torch.compiler.assume_constant_result
def training_dtype() -> torch.dtype | None:
    """Read the precision fixed for one trace. A cutoff retraces the training lower."""
    return _training_dtype.get()


def amp_device_error(dtype: torch.dtype, device: torch.device) -> str | None:
    """Describe an unsupported CUDA precision for trainer and direct model calls."""
    major, _ = torch.cuda.get_device_capability(device)
    mode, minimum = ("bf16", 8) if dtype is torch.bfloat16 else ("fp16", 7)
    if major >= minimum:
        return None
    hint = "Use 'fp16' instead." if major >= 7 else "Disable mixed precision."
    return f"{mode} requires CUDA compute capability {minimum}.0 or higher. {hint}"


# Bounded growth keeps scaled gradients and the reciprocal multiplier well
# inside the FP32 exponent range, including when the pullback normalizes seeds.
_MAX_LOSS_SCALE = float(2**20)


class TrainingAmpPolicy:
    """Resolve the active training precision from an absolute step number."""

    def __init__(self, spec: str | None, device: torch.device) -> None:
        self._schedule = AmpSchedule.parse(spec)
        self.cutoff_step = 0
        self.dtype: torch.dtype | None = None
        self.scaler: torch.amp.GradScaler | None = None
        self._scale = 1.0
        self._status: torch.Tensor | None = None
        self._skip: torch.Tensor | None = None
        self._norm_done: torch.cuda.Event | None = None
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
                self._scale = self.scaler.get_scale()
        else:
            self.scaler = None

    def restore(self, state: dict[str, Any] | None) -> None:
        """Restore the scale only when the resumed step uses FP16."""
        if state is not None and self.scaler is not None:
            self._accept_scale(state["scale"])
            self.scaler.load_state_dict({**state, "scale": self._scale})

    def device_scale(self) -> torch.Tensor:
        """Read the scale after GradScaler has initialized it on the loss device."""
        assert self.scaler is not None
        return self.scaler._check_scale_growth_tracker("unscale")[0]

    def record_norm(self, norm: torch.Tensor, grad_scale: torch.Tensor) -> torch.Tensor:
        """Queue the native scale update and publish the same-step overflow decision.

        The global norm includes every DDP gradient before ZeRO partitions the
        parameters. Its predicate has a stable address for optimizer graph replay.
        """
        scaler = self.scaler
        assert scaler is not None
        if self._status is None:
            self._status = torch.empty(
                2, device="cpu", dtype=torch.float32, pin_memory=True
            )
            self._skip = torch.empty((), device=norm.device, dtype=torch.bool)
            self._norm_done = torch.cuda.Event()
        assert self._skip is not None and self._norm_done is not None
        scale, growth = scaler._check_scale_growth_tracker("update")
        # The optimizer consumes the combined multiplier in FP32. Its
        # conversion can overflow even when the FP64 gradient norm is zero.
        torch.logical_not(
            torch.isfinite(norm) & torch.isfinite(grad_scale.float()), out=self._skip
        )
        # GradScaler.step would scan every gradient again, including on ranks
        # that own only one optimizer shard. The norm already supplies its flag.
        torch._amp_update_scale_(
            scale,
            growth,
            self._skip.float(),
            scaler.get_growth_factor(),
            scaler.get_backoff_factor(),
            scaler.get_growth_interval(),
        )
        scale.clamp_max_(_MAX_LOSS_SCALE)
        self._status.copy_(torch.stack((self._skip, scale)), non_blocking=True)
        self._norm_done.record(torch.cuda.current_stream(norm.device))
        return self._skip

    def finish_update(self) -> bool:
        """Wait only for the norm record while optimizer and EMA work is in flight."""
        assert self._norm_done is not None and self._status is not None
        self._norm_done.synchronize()
        skip, scale = self._status.tolist()
        self._accept_scale(scale)
        return not skip

    def update_scale(self) -> bool:
        """Return whether the optimizer applied the update, reading the scale once."""
        if self.scaler is None:
            return True
        self.scaler.update()
        self.device_scale().clamp_max_(_MAX_LOSS_SCALE)
        return self._accept_scale(self.scaler.get_scale())

    def _accept_scale(self, value: float) -> bool:
        limits = torch.finfo(torch.float32)
        if not limits.tiny <= value <= limits.max:
            raise FloatingPointError(f"Invalid FP16 loss scale {value}")
        value = min(value, _MAX_LOSS_SCALE)
        applied = value >= self._scale
        self._scale = value
        return applied

    def applied(self) -> AbstractContextManager:
        """Expose the current precision through the training forward and pullback."""
        return precision_scope(self.dtype)


@contextmanager
def precision_scope(dtype: torch.dtype | None) -> Iterator[None]:
    """Override descriptor precision for the duration of one computation."""
    if dtype is None:
        yield
        return
    token = _training_dtype.set(dtype)
    try:
        yield
    finally:
        _training_dtype.reset(token)


def resolve_amp_mode(descriptor: Any) -> torch.dtype | None:
    """Select an autocast dtype without changing the serialized descriptor."""
    if hvp_method() is not None:
        return None
    if not descriptor.training:
        return torch.bfloat16 if descriptor.use_amp_infer else None
    override = training_dtype()
    if override is None:
        return torch.bfloat16 if descriptor.use_amp else None
    return None if override is torch.float32 else override


def supports_block_kernels(training: bool) -> bool:
    """Check the derivative order and precision of one descriptor invocation."""
    if not training:
        return hvp_method() is None
    return (
        hvp_method() != "exact"
        and training_dtype() is not torch.float16
        and not (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") is torch.float16
        )
    )


def descriptor_amp_context(descriptor: Any) -> AbstractContextManager:
    """Autocast the descriptor alone for models without a narrower precision region."""
    if not descriptor.training or descriptor.manages_amp:
        return nullcontext()
    dtype = training_dtype()
    if dtype in (None, torch.float32):
        return nullcontext()
    return torch.autocast("cuda", dtype=dtype)
