# SPDX-License-Identifier: LGPL-3.0-or-later
"""Load DeePMD-kit PyTorch operators and query device registrations."""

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

from deepmd.execution.runtime.native import (
    load,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )


_DISPATCH_KEYS: dict[str, str] = {"cpu": "CPU", "cuda": "CUDA"}


def has_op(
    op_name: str,
    device: str | torch.device = "cpu",
    *,
    namespace: str = "deepmd",
    allow_composite: bool = True,
) -> bool:
    """Check for a device kernel or an allowed device-independent decomposition.

    A schema alone can describe an operator built for another device. A
    composite implementation can serve ordinary calls, while a fused engine
    requires registration under the target device's own dispatch key.
    Registration alone does not imply that a GPU is visible or that the
    PyTorch build supports a vendor-specific implementation.
    """
    kind = device.type if isinstance(device, torch.device) else device
    if kind not in _DISPATCH_KEYS:
        kind = torch.device(kind).type
    dispatch_key = _DISPATCH_KEYS.get(kind)
    if dispatch_key is None:
        return False
    if load() is None:
        return False
    qualified = f"{namespace}::{op_name}"
    if not torch._C._dispatch_has_kernel(qualified):
        return False
    if torch._C._dispatch_has_kernel_for_dispatch_key(qualified, dispatch_key):
        return True
    return allow_composite and torch._C._dispatch_has_kernel_for_dispatch_key(
        qualified, "CompositeImplicitAutograd"
    )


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


def lower_deployment_operators(
    graph: torch.fx.GraphModule, operators: tuple[str, ...]
) -> None:
    """Apply bound kernels that require the complete response graph."""
    if not operators:
        return
    from deepmd.execution.kernels.device.nv.dpa4.cuda import (
        channel_projection,
    )

    if channel_projection.OPERATOR in operators:
        channel_projection.lower(graph)


def register_archive_kernels() -> None:
    """Register deployment operators without constructing their descriptors.

    The Triton modules define operator schemas. Native operators acquire
    their fake implementations here for exported program placement.
    """
    from deepmd.execution.kernels.device.nv.dpa4.cuda import (  # noqa: F401
        channel_projection,
        edge_radial,
        grid_pair,
        so2_conv,
        wigner_dense,
        wigner_runs,
        zonal_scatter,
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.attention import (  # noqa: F401
        flash_attention as flash_atten,
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.mixing import (  # noqa: F401
        gated_activation,
        radial_mix,
        so2_block_gemm,
        so2_rotate_mix,
        so2_stack,
        so2_stack_fp16x3,
    )
    from deepmd.execution.kernels.device.nv.dpa4.triton.rotation import (  # noqa: F401
        so2_rotation,
        wigner_monomials,
    )
    from deepmd.execution.kernels.device.nv.graph import (  # noqa: F401
        env_mat,
        triton_force,
    )
