# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pointwise embedding lookup for eager and traced tabulation."""

import torch
from torch._subclasses.fake_tensor import (
    is_fake,
)
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.compression.tabulate import tabulate_points as _tabulate_points
from deepmd.pt_expt.common import (
    cached_inference_weights,
)
from deepmd.pt_expt.runtime.precision import (
    hvp_method,
)


def host_table_info(table_info: torch.nn.ParameterList) -> tuple[torch.Tensor, ...]:
    """Read interpolation bounds on the host, as required by native launchers."""
    info = table_info[0]
    # Traced and batched tensors do not represent persistent model storage.
    if (
        info.is_cpu
        or table_info.training
        or torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or torch._C._are_functorch_transforms_active()
    ):
        return tuple(item.cpu().contiguous() for item in table_info)

    def prepare() -> tuple[torch.Tensor, ...]:
        # A later force evaluation can save these constants for backward,
        # even when the first lookup runs in inference mode.
        with torch.inference_mode(False):
            return tuple(item.detach().cpu().contiguous() for item in table_info)

    # Module.to can replace parameter storage without changing the parameter
    # identity or version. Storage objects distinguish a dtype round trip even
    # when the allocator would otherwise reuse the same addresses.
    layout = tuple(item.untyped_storage() for item in table_info)
    return cached_inference_weights(
        table_info, prepare, device=info.device, layout=layout
    )


def tabulate_points(
    tables: torch.nn.ParameterList,
    table_info: torch.nn.ParameterList,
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
    from deepmd.pt_expt.runtime.cxx_op import (
        has_op,
    )

    op = "tabulate_fusion_se_t_tebd" if angular else "tabulate_fusion_se_r"
    if (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or torch._C._are_functorch_transforms_active()
        or is_fake(x)
        or hvp_method() == "exact"
        or not has_op(op, x.device)
    ):
        return _tabulate_points(tables, table_info, x, index=index, angular=angular)

    # Singleton neighbor dimensions preserve each point's embedding without
    # padding centers or reducing adjacent entries.
    table = tables[index].contiguous()
    width = table.shape[1] // 6
    info = host_table_info(table_info)[index]
    points = x.reshape(x.shape[0], 1).contiguous()
    if angular:
        values = torch.ops.deepmd.tabulate_fusion_se_t_tebd(
            table, info, points, points.unsqueeze(-1), width
        )[0]
    else:
        values = torch.ops.deepmd.tabulate_fusion_se_r(table, info, points, width)[0]
    return values.reshape(x.shape[0], width)
