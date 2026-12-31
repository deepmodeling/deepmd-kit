# SPDX-License-Identifier: LGPL-3.0-or-later
"""FX decomposition and graph transformations for physical derivatives."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

if TYPE_CHECKING:
    from types import (
        NotImplementedType,
    )


def stop_gradient(value: torch.Tensor) -> torch.Tensor:
    """Keep an intentional differentiation boundary in a decomposed FX trace."""
    from torch.fx.experimental.proxy_tensor import (
        get_proxy_mode,
    )

    if get_proxy_mode() is None:
        return value.detach()
    # A traced backward contains both explicit stops and incidental detaches
    # of saved activations. Tag the former at their point of definition.
    with (
        torch.fx.traceback.preserve_node_meta(),
        torch.fx.traceback.annotate({"deepmd_stop_gradient": True}),
    ):
        return value.detach()


def differentiable_graph(module: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Build the derivative program in a single traversal of a make_fx trace.

    Saved activations carry incidental detach nodes that would disconnect
    force losses from the trainable parameters. Explicit gradient stops
    retain the marker supplied by :func:`stop_gradient`. Copying into a
    fresh graph also avoids stale node links after in-place detach removal.

    Symbolic size queries use tensor methods to support vmap and size-one
    specialization. A reshape preserves views when possible and handles
    transposed runtime strides that differ from those of a fake tensor.
    """
    aten = torch.ops.aten
    methods = {aten.sym_numel.default: "numel", aten.sym_size.int: "size"}
    graph = torch.fx.Graph()
    values: dict[torch.fx.Node, torch.fx.Node] = {}
    for node in module.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is aten.detach.default
            and not node.meta.get("custom", {}).get("deepmd_stop_gradient")
        ):
            values[node] = values[node.args[0]]
            continue
        copy = graph.node_copy(node, values.__getitem__)
        values[node] = copy
        if node.op != "call_function":
            continue
        if node.target in methods:
            copy.op = "call_method"
            copy.target = methods[node.target]
        elif node.target is aten.view.default:
            copy.target = aten.reshape.default
    if any(node.meta.get("unbacked_bindings") for node in graph.nodes):
        from torch._functorch.compile_utils import (
            fx_graph_cse,
        )

        # Repeated selections must share their data-dependent dimensions
        # before AOTAutograd partitions the forward and backward programs.
        # Merging them after shape propagation leaves the backward inputs
        # with expressions in symbols that the forward no longer computes.
        graph = fx_graph_cse(graph)
    graph.lint()
    return torch.fx.GraphModule(module, graph)


def _batched_index_add(
    base: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    *,
    alpha: float = 1,
) -> torch.Tensor:
    """Keep each cotangent's scatter destination independent under vmap.

    Inductor can reuse a broadcast zero base for index_add, aliasing all
    directions in the destination. An explicit scatter index preserves
    the direction axis without materializing the expanded indices.
    """
    shape = [1] * source.ndim
    shape[dim] = -1
    values = source if alpha == 1 else source * alpha
    return torch.scatter_add(base, dim, index.reshape(shape).expand_as(source), values)


def _batched_empty_strided(
    source: torch.Tensor, size: list[int], stride: list[int], **options: Any
) -> torch.Tensor | NotImplementedType:
    """Preserve the batch axis of same-layout FFT adjoint allocations.

    The batching rule for new_empty_strided requires concrete dimensions.
    An allocation like its contiguous source retains symbolic mesh sizes.
    """
    if (
        source.is_contiguous()
        and tuple(size) == source.shape
        and tuple(stride) == source.stride()
    ):
        return torch.empty_like(source, **options)
    return NotImplemented


def _scalar_embedding_mm(
    left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor | NotImplementedType:
    """Trace a scalar embedding and its transpose pullback as vector operations.

    The pullback of a scalar embedding can feed a column with strides
    (1, N) to several operations. Inductor orders these strides for mm,
    but N can depend on which edges survived selection, including N <= 1.
    The forward map is an outer product and its adjoint contracts the
    feature axis. Half-precision products in the pullback must accumulate
    before rounding to the output type, as they do in matrix multiplication.
    """
    rows, width = left.shape
    if isinstance(width, int) and width == 1:
        return left * right
    if isinstance(rows, int) and rows == 1:
        dtype = left.dtype
        if dtype in (torch.float16, torch.bfloat16):
            left, right = left.float(), right.float()
        return (left.mT * right).sum(dim=0, keepdim=True).to(dtype)
    return NotImplemented


def graph_decompositions(
    *, compute_hessian: bool = False, bounded: bool = False
) -> dict[Any, Any]:
    """Expose differentiable backward operations and dynamic batch axes to FX.

    Decomposing SiLU keeps its force differentiable. The sign backward
    otherwise reads concrete tensor sizes during symbolic tracing.
    """
    from torch._decomp import (
        get_decompositions,
    )

    table = get_decompositions(
        [torch.ops.aten.silu_backward.default, torch.ops.aten.sgn.default]
    )
    if bounded:
        table[torch.ops.aten.mm.default] = _scalar_embedding_mm
    if compute_hessian:
        table[torch.ops.aten.index_add.default] = _batched_index_add
        table[torch.ops.aten.new_empty_strided.default] = _batched_empty_strided
    return table
