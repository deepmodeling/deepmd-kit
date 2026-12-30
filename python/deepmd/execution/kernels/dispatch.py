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

import os
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from functools import (
    cache,
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
    resolve_device,
)
from deepmd.execution.runtime.policy import (
    infer_amp_enabled,
)
from deepmd.execution.runtime.precision import (
    hvp_method,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )


_TRUE_VALUES = ("1", "true", "yes", "on")


class _Target(NamedTuple):
    device: torch.device
    # A deployment traces host examples under the target kernel policy.
    trace_levels: dict[str, str] | None


_target: ContextVar[_Target | None] = ContextVar("kernel_target", default=None)


def backend_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve the execution device independently of CPU tracing tensors."""
    if device is None:
        active = _target.get()
        if active is None:
            from deepmd.execution.runtime import (
                env,
            )

            device = env.DEVICE
        else:
            device = active.device
    elif isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


@torch.compiler.assume_constant_result
def tuning_device(device: torch.device | None = None) -> int | None:
    """Return the CUDA index for an eager kernel or a deployment trace."""
    if not torch.cuda.is_available():
        return None
    target = _target.get()
    if target is not None and (device is None or target.trace_levels is not None):
        device = target.device
    if device is not None:
        if device.type != "cuda":
            return None
        if device.index is not None:
            return device.index
    return torch.cuda.current_device()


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


def parameter_device() -> torch.device:
    """Load a tracing snapshot on the host and live parameters on their target."""
    active = _target.get()
    if active is not None and active.trace_levels is not None:
        return torch.device("cpu")
    return backend_device()


@contextmanager
def kernel_target(
    device: torch.device, *, trace_levels: dict[str, str] | None = None
) -> Iterator[None]:
    """Bind device and optional export settings to the current execution context."""
    active = _target.get()
    if trace_levels is None and active is not None:
        trace_levels = active.trace_levels
    token = _target.set(_Target(device, trace_levels))
    try:
        yield
    finally:
        _target.reset(token)


@torch.compiler.assume_constant_result
def kernel_setting(name: str) -> str:
    """Read an operator policy without mutating the process environment."""
    active = _target.get()
    if name in (
        "DP_CUDA_INFER",
        "DP_CUDA_TRAIN",
        "DP_TRITON_INFER",
        "DP_TRITON_TRAIN",
        "DP_CUTE_INFER",
        "DP_CUTILE_INFER",
    ):
        # Without a bound target the levels also configure CPU reference
        # wrappers. A bound session always follows its deployment device.
        if active is not None and not is_nvidia(active.device):
            return "0"
        if active is None and not is_nvidia("cuda") and backend_device_type() == "cuda":
            return "0"
    if (
        active is not None
        and active.trace_levels is not None
        and name in active.trace_levels
    ):
        return active.trace_levels[name]
    return os.environ.get(name, "0")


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

    Level one enables the environment and convolution kernels, rotations,
    radial mixing and force assembly. Level two uses tuned launch tables
    and the fused DPA4 value path. Level three also permits validated
    DPA4 split-compensated fp16x3 stacks.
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

    Level zero disables CUDA training kernels. Level one selects individual
    operators and accepts the Boolean spellings of the training switch.
    Level two also enables whole-model CUDA training for models whose
    descriptor provides a training engine.
    """
    raw = kernel_setting("DP_CUDA_TRAIN").strip().lower()
    if raw in _TRUE_VALUES:
        return 1
    if raw in ("0", "false", "no", "off"):
        return 0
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
        if hasattr(module, "set_export_device"):
            module.set_export_device(device)
        if hasattr(module, "_force_block_diag_matmul"):
            module._force_block_diag_matmul = device.type != "cpu"
        if hasattr(module, "_force_fused_scatter"):
            module._force_fused_scatter = is_nvidia(device)
        if hasattr(module, "_force_fused_geometry"):
            module._force_fused_geometry = is_nvidia(device)
        if (grid_pair := getattr(module, "_grid_pair_fn", None)) is not None:
            module._grid_pair_fn = partial(grid_pair, target_device=device)


@torch.compiler.assume_constant_result
def backend_device_type() -> str:
    """Return the execution device type for operator selection."""
    return backend_device().type


def _fused_inference_enabled(cuda_level: int) -> bool:
    if hvp_method() is not None:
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
    if not hasattr(torch.ops.deepmd, name):
        return
    qualified = f"deepmd::{name}"
    torch.library.register_fake(qualified)(fake)
    if cpu is not None and not operator_available(name, device="cpu"):
        _reference_library().impl(name, cpu)
    if backward is not None:
        torch.library.register_autograd(
            qualified, backward, setup_context=setup_context
        )


def ensure_exported_kernels() -> None:
    """Register all Triton inference schemas before loading an exported graph.

    A deployment can include operators from different functional groups.
    Loading a program directly does not construct the originating descriptor.
    """
    from deepmd.execution.kernels.dpa4.gpu.nv.triton import (  # noqa: F401
        flash_atten,
        radial_mix,
        segment_softmax,
        so2_block_gemm,
        so2_rotation,
        so2_stack_fp16x3,
        so2_value_path,
        wigner_monomials,
    )
    from deepmd.execution.kernels.environment.gpu.nv import (  # noqa: F401
        env_mat,
    )
    from deepmd.execution.kernels.graph.gpu.nv import (  # noqa: F401
        triton_force,
    )


def use_cute_infer() -> bool:
    """Select the optional CUTLASS CuTe-DSL value path for eager inference."""
    if kernel_setting("DP_CUTE_INFER").strip().lower() not in _TRUE_VALUES:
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
    if kernel_setting("DP_CUTILE_INFER").strip().lower() not in _TRUE_VALUES:
        return False
    if not is_nvidia(backend_device_type()):
        return False
    from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
        CUTILE_AVAILABLE,
    )

    if not CUTILE_AVAILABLE:
        raise RuntimeError("DP_CUTILE_INFER requires the cuda.tile Python package.")
    return True


def use_amp_infer() -> bool:
    """Return whether bf16 autocast is enabled for inference.

    The flag is controlled by the ``DP_AMP_INFER`` environment variable and is
    read at module construction time. It controls inference independently of
    the descriptor's ``use_amp`` option; training follows ``use_amp`` regardless
    of this environment variable.

    Returns
    -------
    bool
        ``True`` when ``DP_AMP_INFER`` is set to a truthy value.
    """
    return infer_amp_enabled(kernel_setting("DP_AMP_INFER"))
