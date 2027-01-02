# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pointwise tabulated embeddings for edges and edge pairs."""

import torch
from torch._subclasses.fake_tensor import (
    is_fake,
)
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)
from torch.utils.weak import (
    WeakIdRef,
    WeakTensorKeyDictionary,
)

from deepmd.dpmodel.compression.tabulate import tabulate_points as _tabulate_points
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
    DescrptSeAttenV2,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.dpmodel.nn.state.module import (
    BufferList,
)
from deepmd.execution.runtime.precision import (
    hvp_method,
)

# Grid copies follow their device tensors and stay outside serialized modules.
_HOST_GRIDS = WeakTensorKeyDictionary()


def _host_table_info(table_info: BufferList, index: int) -> torch.Tensor:
    """Read interpolation bounds on the host, as required by native launchers."""
    info = table_info[index]
    if info.is_cpu or table_info.training:
        return info.cpu().contiguous()

    # A module transfer or a new view of the same storage can change the
    # grid without changing the tensor identity or version. The cache
    # must not extend the lifetime of the device allocation.
    stamp = None
    if not info.is_inference():
        stamp = (
            WeakIdRef(info.untyped_storage()),
            info.data_ptr(),
            info.shape,
            info.stride(),
            info.dtype,
            info._version,
        )
        entry = _HOST_GRIDS.get(info)
        if entry is not None and entry[0] == stamp:
            return entry[1]

    # Backward can save this constant even after an inference-only first call.
    with torch.inference_mode(False):
        grid = info.detach().cpu().contiguous()
    if stamp is not None:
        _HOST_GRIDS[info] = stamp, grid
    return grid


def tabulate_points(
    tables: BufferList,
    table_info: BufferList,
    x: torch.Tensor,
    *,
    index: int = 0,
    angular: bool = False,
) -> torch.Tensor:
    """Evaluate one embedding per edge or edge pair with shape (npoints, width).

    Native operators access concrete storage and differentiate their backward
    only with respect to the incoming gradient. Symbolic and transformed
    tensors and exact coordinate derivatives use the differentiable spline
    on the same coefficients.
    """
    from deepmd.execution.kernels.matching.registration import (
        has_op,
    )

    if (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or torch._C._are_functorch_transforms_active()
        or is_fake(x)
        or hvp_method() == "exact"
        or not has_op("tabulate_points", x.device)
    ):
        return _tabulate_points(tables, table_info, x, index=index, angular=angular)

    points = x.reshape(x.shape[0])
    if x.dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    return torch.ops.deepmd.tabulate_points(
        tables[index].contiguous(),
        _host_table_info(table_info, index),
        points.contiguous(),
        angular,
    ).to(dtype=x.dtype)


TABULATED_DESCRIPTORS = frozenset(
    (
        DescrptDPA1,
        DescrptSeAttenV2,
        DescrptDPA2,
        DescrptSeA,
        DescrptSeR,
        DescrptSeT,
        DescrptSeTTebd,
    )
)
