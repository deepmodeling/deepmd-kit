# SPDX-License-Identifier: LGPL-3.0-or-later
"""Active PyTorch precision and derivative scopes."""

from __future__ import (
    annotations,
)

import os
from contextlib import (
    ExitStack,
    contextmanager,
    nullcontext,
)
from contextvars import (
    ContextVar,
)
from threading import (
    Condition,
    Lock,
    local,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.execution.runtime.target import (
    is_nvidia,
    kernel_setting,
    parse_boolean,
    tracing_target,
)
from deepmd.tensors.device import (
    require_dtype,
    resolve_device,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from contextlib import (
        AbstractContextManager,
    )


_TF32_INFER_PRECISIONS = {"0": "highest", "1": "high", "2": "medium"}


class ValidationPolicy(NamedTuple):
    """Resolved execution settings shared by training and validation."""

    compiled_infer: bool = False
    matmul_precision: str = "highest"
    amp_infer: bool = False


_validation: ContextVar[ValidationPolicy | None] = ContextVar(
    "validation_policy", default=None
)


@contextmanager
def validation_policy(policy: ValidationPolicy | None) -> Iterator[None]:
    """Bind a trainer's settings or use independent prediction defaults."""
    token = _validation.set(policy)
    try:
        yield
    finally:
        _validation.reset(token)


def infer_matmul_precision() -> str:
    """Resolve FP32 matmul precision for independent inference."""
    value = os.environ.get("DP_TF32_INFER", "0").strip()
    if value not in _TF32_INFER_PRECISIONS:
        raise ValueError(f"DP_TF32_INFER must be one of 0/1/2, got {value!r}")
    return _TF32_INFER_PRECISIONS[value]


def _activation_checkpointing_requested() -> bool:
    """Read the recomputation preference for an eager evaluation."""
    return parse_boolean("DP_ACT_INFER", os.environ.get("DP_ACT_INFER", "0"))


class PredictionPrecision(NamedTuple):
    """Effective settings for a source prediction and its cached features."""

    device: torch.device
    dtype: torch.dtype
    matmul_precision: str
    amp: bool
    activation_checkpointing: bool


def prediction_precision(
    device: torch.device | str | None = None,
) -> PredictionPrecision:
    """Resolve independent source prediction settings before loading weights.

    Parameters
    ----------
    device : torch.device or str, optional
        Execution device. The default follows the process device selection.

    Returns
    -------
    PredictionPrecision
        Device, coordinate dtype, FP32 matrix multiplication precision and
        requested BF16 and activation recomputation modes for supported layers.
    """
    target = resolve_device(device)
    dtype = interface_dtype(torch)
    require_dtype(target, dtype, "Source coordinate input")
    matmul = infer_matmul_precision()
    if target.type != "cuda":
        matmul = torch.get_float32_matmul_precision()
    return PredictionPrecision(
        target,
        dtype,
        matmul,
        parse_boolean("DP_AMP_INFER", os.environ.get("DP_AMP_INFER", "0")),
        _activation_checkpointing_requested(),
    )


# Bindings describe available operators. The active objective determines
# which derivative orders an invocation of a shared module must support.
_hvp_method: ContextVar[str | None] = ContextVar("hvp_method", default=None)
_parameter_gradients: ContextVar[bool] = ContextVar(
    "parameter_gradients", default=False
)


@contextmanager
def parameter_gradient_scope() -> Iterator[None]:
    """Preserve a parameter pullback independently of the module's training mode."""
    token = _parameter_gradients.set(True)
    try:
        yield
    finally:
        _parameter_gradients.reset(token)


@torch.compiler.assume_constant_result
def parameter_gradients_enabled() -> bool:
    """Whether selected outputs participate in an outer parameter pullback."""
    return _parameter_gradients.get()


@torch.compiler.assume_constant_result
def supports_inference_kernels() -> bool:
    """Allow implementations with only a first-order geometry pullback."""
    return _hvp_method.get() is None and not parameter_gradients_enabled()


@contextmanager
def hvp_scope(method: str) -> Iterator[None]:
    """Select the coordinate derivative contract of one objective."""
    token = _hvp_method.set(method)
    try:
        yield
    finally:
        _hvp_method.reset(token)


@torch.compiler.assume_constant_result
def hvp_method() -> str | None:
    """Return the active Hessian projection method, if any."""
    return _hvp_method.get()


# A missing schedule and the FP32 phase after a cutoff both disable autocast.
_training_dtype: ContextVar[torch.dtype | None] = ContextVar(
    "training_dtype", default=None
)


@torch.compiler.assume_constant_result
def training_dtype() -> torch.dtype | None:
    """Read the precision fixed for one trace. A cutoff retraces the training lower."""
    return _training_dtype.get()


@contextmanager
def precision_scope(dtype: torch.dtype | None) -> Iterator[None]:
    """Bind a training schedule or force full precision for one computation."""
    token = _training_dtype.set(dtype)
    try:
        yield
    finally:
        _training_dtype.reset(token)


def amp_device_error(dtype: torch.dtype, device: torch.device) -> str | None:
    """Check NVIDIA compute capability for training and direct model calls."""
    if not is_nvidia(device):
        return None
    major, _ = torch.cuda.get_device_capability(device)
    mode, minimum = ("bf16", 8) if dtype is torch.bfloat16 else ("fp16", 7)
    if major >= minimum:
        return None
    hint = "Use 'fp16' instead." if major >= 7 else "Disable mixed precision."
    return f"{mode} requires CUDA compute capability {minimum}.0 or higher. {hint}"


_evaluation_amp: ContextVar[bool | None] = ContextVar("evaluation_amp", default=None)
_activation_checkpointing: ContextVar[bool | None] = ContextVar(
    "activation_checkpointing", default=None
)


@contextmanager
def evaluation_amp(enabled: bool) -> Iterator[None]:
    """Apply one evaluator's precision without mutating a shared module."""
    token = _evaluation_amp.set(enabled)
    try:
        yield
    finally:
        _evaluation_amp.reset(token)


@contextmanager
def prediction_scope(settings: PredictionPrecision) -> Iterator[None]:
    """Bind source operations using the settings resolved at session open."""
    with evaluation_amp(settings.amp):
        token = _activation_checkpointing.set(settings.activation_checkpointing)
        try:
            yield
        finally:
            _activation_checkpointing.reset(token)


def activation_checkpointing_enabled() -> bool:
    """Resolve recomputation at binding time for calls outside a source session."""
    enabled = _activation_checkpointing.get()
    if enabled is not None:
        return enabled
    policy = _validation.get()
    return _activation_checkpointing_requested() and (
        policy is None or not policy.compiled_infer
    )


@torch.compiler.assume_constant_result
def evaluation_amp_enabled() -> bool:
    """Use the bound evaluation policy or resolve an unbound invocation."""
    if hvp_method() is not None:
        return False
    enabled = _evaluation_amp.get()
    if enabled is not None:
        return enabled
    policy = _validation.get()
    if policy is not None and not tracing_target():
        return policy.amp_infer
    return parse_boolean("DP_AMP_INFER", kernel_setting("DP_AMP_INFER"))


def _autocast_dtype(training: bool) -> torch.dtype | None:
    """Use the training schedule or the independently bound evaluation mode."""
    if not training:
        return torch.bfloat16 if evaluation_amp_enabled() else None
    if hvp_method() is not None:
        return None
    dtype = training_dtype()
    return None if dtype is torch.float32 else dtype


def supports_block_kernels(training: bool) -> bool:
    """Check the derivative order and precision of one descriptor invocation."""
    if (
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") is torch.float16
    ):
        return False
    if not training:
        return supports_inference_kernels()
    return hvp_method() != "exact" and training_dtype() is not torch.float16


def _descriptor_autocast(training: bool) -> AbstractContextManager[None]:
    """Apply training autocast to a descriptor with no narrower precision region."""
    if not training:
        return nullcontext()
    dtype = _autocast_dtype(training)
    if dtype is None:
        return nullcontext()
    return torch.autocast("cuda", dtype=dtype)


class _MatmulPrecision:
    """Admit compatible use of the process-wide setting in groups."""

    def __init__(self) -> None:
        self._admit = Lock()
        self._lock = Lock()
        self._idle = Condition(self._lock)
        self._users = 0
        self._override: str | None = None
        self._host: str

    def join(self, level: str | None) -> None:
        # The first incompatible request holds admission until the running
        # group finishes. Existing users can always leave.
        with self._admit, self._lock:
            if level is not None:
                if self._override is None:
                    self._host = torch.get_float32_matmul_precision()
                if level == self._host:
                    level = None
            while self._users and self._override != level:
                self._idle.wait()
            if not self._users and level is not None:
                torch.set_float32_matmul_precision(level)
                self._override = level
            self._users += 1

    def leave(self) -> None:
        with self._lock:
            self._users -= 1
            if not self._users:
                if self._override is not None:
                    torch.set_float32_matmul_precision(self._host)
                    self._override = None
                if self._admit.locked():
                    self._idle.notify()


class _Requests(local):
    def __init__(self) -> None:
        self.levels: list[str | None] = []


_matmul = _MatmulPrecision()
_requests = _Requests()


class _MatmulScope:
    """Suspend an outer level before requesting an incompatible one."""

    def __init__(self, level: str | None) -> None:
        self._level = level

    def __enter__(self) -> None:
        levels = _requests.levels
        if not levels:
            _matmul.join(self._level)
        elif levels[-1] != self._level:
            # A nested caller releases its level before waiting. If PyTorch
            # rejects the requested setting, the outer scope remains active.
            with ExitStack() as rollback:
                _matmul.leave()
                rollback.callback(_matmul.join, levels[-1])
                _matmul.join(self._level)
                rollback.pop_all()
        levels.append(self._level)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        levels = _requests.levels
        levels.pop()
        if not levels:
            _matmul.leave()
        elif levels[-1] != self._level:
            _matmul.leave()
            _matmul.join(levels[-1])


_host = _MatmulScope(None) if torch.backends.cuda.is_built() else nullcontext()


def host_matmul_precision() -> AbstractContextManager[None]:
    """Protect CPU and compiled BLAS calls from a concurrent GPU override."""
    return _host


class MatmulPrecisionPolicy:
    """
    Select FP32 matrix multiplication precision for each forward mode.

    Training follows ``training.enable_tf32``. Validation uses the precision
    resolved for the training run. Independent evaluation defaults to the
    precision selected by ``DP_TF32_INFER`` at construction.

    Parameters
    ----------
    enable_tf32 : bool
        Whether training forwards may use TF32 tensor cores.
    device : torch.device
        Device on which the matrix multiplications execute.
    eval_precision : str, optional
        Resolved matrix multiplication precision for validation.
    """

    def __init__(
        self,
        enable_tf32: bool,
        *,
        device: torch.device,
        eval_precision: str | None = None,
    ) -> None:
        self._device_type = device.type
        self.train_precision = "high" if enable_tf32 else "highest"
        self.eval_precision = (
            infer_matmul_precision() if eval_precision is None else eval_precision
        )

    @contextmanager
    def projected(self, method: str) -> Iterator[None]:
        """Keep coordinate second derivatives and their parameter pullbacks at model precision."""
        # Nested projections can use another device or enter under a fresh autocast.
        with (
            hvp_scope(method),
            precision_scope(torch.float32),
            self.applied(training=True),
            torch.autocast(self._device_type, enabled=False),
        ):
            yield

    def applied(self, *, training: bool) -> AbstractContextManager[None]:
        """
        Run a block at the matmul precision of the requested mode.

        Compatible GPU forwards can overlap. A different level waits until
        the active forwards finish. Nested scopes resume their caller's
        precision and the last user restores the host setting. CPU forwards
        retain the host's precision since PyTorch also changes oneDNN settings.

        Parameters
        ----------
        training : bool
            Whether the block is a training forward.
        """
        if self._device_type != "cuda":
            return host_matmul_precision()
        precision = self.train_precision if training else self.eval_precision
        if hvp_method() is not None:
            precision = "highest"
        return _MatmulScope(precision)
