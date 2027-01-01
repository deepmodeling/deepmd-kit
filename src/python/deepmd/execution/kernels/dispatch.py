# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Execution policy and tracing support for device kernels.

Model construction binds individual kernels. Execution selects whole-model
engines according to the requested derivatives. Export applies the deployment
target's kernel settings while tracing the model on CPU.

A kernel package that exists for more than one device is selected by
:func:`fused_operators_enabled` and :func:`fused_energy_force_enabled`, which
resolve against the device the graph will execute on. A package that exists
only on CUDA keeps :func:`cuda_infer_level`.

Value training requires a parameter pullback. Force training also needs the
mixed derivative of energy with respect to coordinates and parameters. An
inference operator only needs to supply the requested physical quantities.
Training and inference policies are independent.
"""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd._library import (
    load,
)
from deepmd.device import (
    resolve_device,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.policy import (
    BOOL_ENV_VALUES,
    parse_boolean,
)
from deepmd.execution.runtime.precision import (
    supports_inference_kernels,
)
from deepmd.execution.runtime.target import (
    backend_device,
    backend_device_type,
    kernel_setting,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )


@cache
def _triton_device(index: int) -> bool:
    """Check the driver against the requested GPU without changing the binding."""
    try:
        import triton
    except ImportError:
        return False
    try:
        device = resolve_device(torch.device("cuda", index))
    except RuntimeError:
        return False
    if torch.cuda.get_device_capability(device)[0] < 7:
        return False
    with torch.cuda.device(device):
        try:
            target = triton.runtime.driver.active.get_current_target()
        except RuntimeError:
            return False
    return target.backend == "cuda"


@torch.compiler.assume_constant_result
def triton_available(device: torch.device) -> bool:
    """Check that Triton can execute the NVIDIA kernels on a live device."""
    if not is_nvidia(device):
        return False
    index = device.index
    if index is None:
        if not torch.cuda.is_available():
            return False
        index = torch.cuda.current_device()
    return _triton_device(index)


def _kernel_level(name: str, levels: tuple[int, ...]) -> int:
    """Parse a numeric level from the active deployment or runtime policy."""
    raw = kernel_setting(name).strip()
    try:
        level = int(raw)
    except ValueError:
        raise ValueError(
            f"{name} must be an integer in {levels}, got {raw!r}"
        ) from None
    if level not in levels:
        raise ValueError(f"{name} must be one of {levels}, got {level}")
    return level


@torch.compiler.assume_constant_result
def _triton_level(name: str, levels: tuple[int, ...]) -> int:
    level = _kernel_level(name, levels)
    if level:
        target = backend_device()
        if target.type == "cuda" and not triton_available(target):
            return 0
    return level


def triton_infer_level() -> int:
    """Select Triton inference kernels for the supported graph layouts.

    Level one permits convolution kernels, rotations, radial mixing and
    force assembly. Level two uses tuned launch tables and the fused DPA4
    value path. Level three also permits validated DPA4 split-compensated
    fp16x3 stacks.
    """
    return _triton_level("DP_TRITON_INFER", (0, 1, 2, 3))


def triton_train_level() -> int:
    """Enable Triton operators with a differentiable parameter pullback.

    Training and inference are independent. Force losses need a second
    derivative through each enabled rotation, mixer and aggregation.
    """
    return _triton_level("DP_TRITON_TRAIN", (0, 1))


def cuda_train_level() -> int:
    """Return the CUDA training level selected by ``DP_CUDA_TRAIN``.

    Level zero disables CUDA training kernels. Level one enables supported
    operators. Level two also permits a whole-model kernel covering all
    requested outputs and derivatives. Built-in models use the same
    operators at both levels. Boolean values select level zero or one.
    """
    raw = kernel_setting("DP_CUDA_TRAIN").strip().lower()
    if raw in BOOL_ENV_VALUES:
        return int(BOOL_ENV_VALUES[raw])
    if raw == "2":
        return 2
    raise ValueError(
        f"DP_CUDA_TRAIN must be one of (0, 1, 2) or a Boolean, got {raw!r}"
    )


def cuda_train_enabled() -> bool:
    """Return whether CUDA training operators are enabled."""
    return cuda_train_level() >= 1


def cuda_infer_level() -> int:
    """Select CUDA inference kernels independently of the Triton policy.

    Level one permits individual descriptor, fitting and force operators.
    Level two also permits compact energy-force evaluators and the fused
    DPA4 SO(2) convolution. The fused convolution covers both the Triton
    value path and the flash aggregation. Its arithmetic budget depends
    on the target GPU and the channel layout.
    """
    return _kernel_level("DP_CUDA_INFER", (0, 1, 2))


def set_dpa4_export_device(model: torch.nn.Module, device: torch.device) -> None:
    """Select DPA4 kernels for the deployment device while tracing on CPU."""
    for module in model.modules():
        if (bind := getattr(module, "set_export_device", None)) is not None:
            bind(device)


def _fused_inference_enabled(cuda_level: int) -> bool:
    if not supports_inference_kernels():
        return False
    device = backend_device_type()
    return device == "cpu" or (is_nvidia(device) and cuda_infer_level() >= cuda_level)


def fused_operators_enabled() -> bool:
    """Return whether the fused graph operators may serve an inference call.

    CPU kernels are enabled by default. CUDA kernels require level one or
    higher. Each operator also checks its target registration and the
    supported model configuration.

    Returns
    -------
    bool
        Whether the descriptor, fitting and force-assembly operators of the
        backend device are selectable.
    """
    return _fused_inference_enabled(1)


def fused_energy_force_enabled() -> bool:
    """Return whether the end-to-end energy-force operator may serve a call.

    The operator collapses the descriptor, the fitting and the analytic force
    and virial assembly into one call that returns the force as a value
    instead of through an autograd tape.

    Returns
    -------
    bool
        Whether the composition is selectable on the backend device.
    """
    return _fused_inference_enabled(2)


_operators: ContextVar[tuple[str, ...] | None] = ContextVar("operators", default=None)


@contextmanager
def torch_operators_only(allowed: tuple[str, ...] = ()) -> Iterator[None]:
    """Restrict a trace to PyTorch and explicitly bound installed operators."""
    token = _operators.set(allowed)
    try:
        yield
    finally:
        _operators.reset(token)


@torch.compiler.assume_constant_result
def operator_available(
    name: str,
    *,
    device: torch.device | str | None = None,
    namespace: str = "deepmd",
) -> bool:
    """Check for a dedicated kernel on the explicit or active execution target.

    Deployment traces may use CPU examples for a CUDA target. Binding and
    compilation resolve the target implementation once per graph. Eager
    requests query the live dispatcher, including later registrations.
    """
    allowed = _operators.get()
    if allowed is not None and name not in allowed:
        return False
    target = backend_device_type() if device is None else torch.device(device).type
    # The dedicated graph and training implementations use NVIDIA kernels.
    # Vendor-neutral operators such as tabulation query the dispatcher directly.
    if target != "cpu" and not is_nvidia(target):
        return False
    return has_op(
        name,
        target,
        namespace=namespace,
        allow_composite=False,
    )


@cache
def _reference_library() -> torch.library.Library:
    # The dispatcher keeps registrations only for the lifetime of the library.
    return torch.library.Library("deepmd", "IMPL", "CPU")


def native_atom_types(atype: torch.Tensor) -> torch.Tensor:
    """Bind integer type indices for native graph and fitting operators."""
    if atype.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"Expected int32 or int64 atom types, got {atype.dtype}")
    return atype.long().contiguous()


def bind_operator(
    name: str,
    fake: Callable[..., Any],
    cpu: Callable[..., Any] | None = None,
    *,
    backward: Callable[..., Any] | None = None,
    setup_context: Callable[..., Any] | None = None,
) -> None:
    """Bind tracing, host reference and autograd rules to a loaded schema.

    Each module installs these rules once at import. Tracing may use host
    examples for another device, whose implementation is checked separately
    when binding a task.
    """
    if load() is None or not hasattr(torch.ops.deepmd, name):
        return
    qualified = f"deepmd::{name}"
    torch.library.register_fake(qualified)(fake)
    if cpu is not None and not operator_available(name, device="cpu"):
        _reference_library().impl(name, cpu)
    if backward is not None:
        torch.library.register_autograd(
            qualified, backward, setup_context=setup_context
        )


def use_cute_infer() -> bool:
    """Select the optional CUTLASS CuTe-DSL value path for eager inference."""
    if not parse_boolean("DP_CUTE_INFER", kernel_setting("DP_CUTE_INFER")):
        return False
    if not is_nvidia(backend_device_type()):
        return False
    from deepmd.execution.kernels.dpa4.gpu.nv.cute import (
        SEZM_CUTE_AVAILABLE,
    )

    if not SEZM_CUTE_AVAILABLE:
        raise RuntimeError("DP_CUTE_INFER requires CUTLASS CuTe-DSL and CUDA bindings.")
    return True


def use_cutile_infer() -> bool:
    """Select the optional cuTile inference path for DPA4 and graph assembly."""
    if not parse_boolean("DP_CUTILE_INFER", kernel_setting("DP_CUTILE_INFER")):
        return False
    if not is_nvidia(backend_device_type()):
        return False
    from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
        CUTILE_AVAILABLE,
    )

    if not CUTILE_AVAILABLE:
        raise RuntimeError("DP_CUTILE_INFER requires the cuda.tile Python package.")
    return True
