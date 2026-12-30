# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symbolic derivative graph lowering and Inductor compilation."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
    flatten_topologies,
)
from deepmd.pt_expt.execution.compat import (
    apply_global_compile_patches,
    build_inductor_compile_options,
    build_make_fx_decompositions,
    rebuild_graph_module,
    relax_views_to_reshapes,
    strip_saved_tensor_detach,
    use_tensor_shape_methods,
)
from deepmd.pt_expt.runtime.precision import (
    training_dtype,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )
    from types import (
        NotImplementedType,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )


def trace_precision(
    device: torch.device,
) -> tuple[torch.dtype | None, torch.dtype | None, str]:
    """Identify the casting and matrix multiplication choices recorded by FX."""
    autocast = (
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type)
        else None
    )
    return training_dtype(), autocast, torch.get_float32_matmul_precision()


def input_dtypes(*fields: torch.Tensor | None) -> tuple[torch.dtype | None, ...]:
    """FX specializes both casts and the presence of optional fields."""
    return tuple(x.dtype if x is not None else None for x in fields)


def topology_inputs(topologies: dict[str, Topology]) -> tuple[torch.Tensor, ...]:
    """Trace geometry derivatives inside the lower without training its inputs."""
    return tuple(
        x.detach() if x.requires_grad else x for x in flatten_topologies(topologies)
    )


def pme_mesh_regime(topologies: dict[str, Topology]) -> str | None:
    """Return the PME operator regime for tracing, or ``None`` without a mesh."""
    mesh = topologies.get(PME_MESH)
    return None if mesh is None else mesh.regime()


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
    feature axis. Both use the operands after autocasting.
    """
    rows, width = left.shape
    if isinstance(width, int) and width == 1:
        return left * right
    if isinstance(rows, int) and rows == 1:
        return (left.mT * right).sum(dim=0, keepdim=True)
    return NotImplemented


def graph_decompositions(*, compute_hessian: bool, bounded: bool) -> dict[Any, Any]:
    """Return the operator decompositions of the traced derivative contract."""
    table = build_make_fx_decompositions()
    if bounded:
        table[torch.ops.aten.mm.default] = _scalar_embedding_mm
    if compute_hessian:
        table[torch.ops.aten.index_add.default] = _batched_index_add
        table[torch.ops.aten.new_empty_strided.default] = _batched_empty_strided
    return table


class HessianLower(torch.nn.Module):
    """Batch a traced force pullback over the Cartesian basis before lowering.

    Symbolic tracing sees one direction. Batching the resulting operations
    preserves the independent dynamic node and edge sizes, and applies the
    direction axis only to quantities that depend on the cotangent.
    """

    def __init__(self, graph: torch.fx.GraphModule, direction_arg: int) -> None:
        super().__init__()
        self.graph = graph
        self.direction_arg = direction_arg

    def forward(self, *inputs: torch.Tensor | None) -> dict[str, torch.Tensor]:
        dims = tuple(0 if i == self.direction_arg else None for i in range(len(inputs)))
        evaluate = torch.vmap(
            self.graph, in_dims=dims, out_dims=(None, -1), randomness="same"
        )
        values, products = evaluate(*inputs)
        values["hessian"] = products
        return values


def _split_hessian(
    graph: torch.fx.GraphModule, direction_arg: int
) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule]:
    """Separate the direction-independent tape from the force pullback.

    vmap batching rules for reductions and slices require input-backed
    sizes. A compact neighborhood defines some sizes through nonzero inside
    the model. Returning the tape across a compilation boundary makes those
    sizes visible as input dimensions of the vectorized pullback.
    """
    inputs = [node for node in graph.graph.nodes if node.op == "placeholder"]
    direction = inputs[direction_arg]
    prepare = torch.fx.Graph()
    pullback = torch.fx.Graph()
    primal: dict[torch.fx.Node, torch.fx.Node] = {}
    tangent = {direction: pullback.placeholder("direction")}
    tape: list[torch.fx.Node] = []

    def bind(node: torch.fx.Node) -> torch.fx.Node:
        if node not in tangent:
            tape.append(primal[node])
            tangent[node] = pullback.placeholder(node.name)
        return tangent[node]

    for node in graph.graph.nodes:
        if node is direction:
            continue
        if node.op == "output":
            values, product = node.args[0]
            pullback.output(({}, bind(product)))
            prepare.output((torch.fx.map_arg(values, primal.__getitem__), tuple(tape)))
        elif all(arg in primal for arg in node.all_input_nodes):
            primal[node] = prepare.node_copy(node, primal.__getitem__)
        else:
            tangent[node] = pullback.node_copy(node, bind)
    return torch.fx.GraphModule(graph, prepare), torch.fx.GraphModule(graph, pullback)


class _SplitHessian(torch.nn.Module):
    """Run the model once and share its saved tensors across Cartesian directions."""

    def __init__(
        self, graph: torch.fx.GraphModule, direction_arg: int, options: dict[str, Any]
    ) -> None:
        super().__init__()
        prepare, pullback = _split_hessian(graph, direction_arg)
        self.direction_arg = direction_arg
        self.prepare = torch.compile(prepare, dynamic=True, options=options)
        self.project = torch.compile(
            HessianLower(pullback, 0), dynamic=True, fullgraph=True, options=options
        )

    def forward(self, *inputs: torch.Tensor | None) -> dict[str, torch.Tensor]:
        i = self.direction_arg
        values, tape = self.prepare(*inputs[:i], *inputs[i + 1 :])
        values.update(self.project(inputs[i], *tape))
        return values


def compile_lower(
    traced_lower: torch.fx.GraphModule,
    compile_opts: dict[str, Any] | None,
    extra_options: dict[str, Any] | None = None,
    *,
    direction_arg: int | None = None,
) -> torch.nn.Module:
    """Compile a traced lower with differentiable geometry and dynamic strides."""
    # make_fx inserts aten.detach.default for saved tensors used in the
    # decomposed autograd.grad backward ops.  These detach nodes break
    # second-order gradient flow (d(force)/d(params) for force training).
    # Preserve explicit gradient stops while restoring paths through
    # the saved activations to trainable parameters.
    strip_saved_tensor_detach(traced_lower, remove_all=True)
    # Fake strides can make make_fx specialize a reshape to an aten.view that
    # is invalid for a runtime transpose. Keep view-compatible cases free and
    # permit a materializing reshape only when the runtime layout requires it.
    relax_views_to_reshapes(traced_lower)
    use_tensor_shape_methods(traced_lower)
    # Rebuild into a fresh graph to eliminate stale C-level node pointers
    # left by erase_node(), which can cause segfaults during dynamo re-trace.
    traced_lower = rebuild_graph_module(traced_lower)

    # This is the common boundary immediately before every pt_expt
    # ``torch.compile`` call. Applying the idempotent process-global patches
    # here leaves eager-only imports untouched while still preceding all
    # Dynamo and Inductor configuration reads.
    apply_global_compile_patches()

    inductor_options = build_inductor_compile_options(inference=False)
    if direction_arg is not None and "triton.persistent_reductions" in inductor_options:
        # Reductions over the direction axis gather through atom indices.
        # A tiled reduction can issue out-of-range indirect loads on its
        # partial tile. Persistent kernels keep the short reduction intact.
        inductor_options["triton.persistent_reductions"] = True
    if extra_options:
        inductor_options.update(extra_options)
    if compile_opts:
        inductor_options.update(compile_opts)

    if direction_arg is not None and any(
        node.meta.get("unbacked_bindings") for node in traced_lower.graph.nodes
    ):
        return _SplitHessian(traced_lower, direction_arg, inductor_options)
    lower = (
        traced_lower
        if direction_arg is None
        else HessianLower(traced_lower, direction_arg)
    )
    return torch.compile(
        lower,
        backend="inductor",
        fullgraph=direction_arg is not None,
        dynamic=True,
        options=inductor_options,
    )


class CompiledRegion:
    """Compile the differentiable part of one task adjoining a CUDA descriptor."""

    def __init__(
        self, model: torch.nn.Module, compile_opts: dict[str, Any] | None = None
    ) -> None:
        self.model = model
        self.compile_opts = compile_opts
        self._graphs: dict[tuple, torch.nn.Module] = {}

    def clear(self) -> None:
        """Release compiled training graphs at the precision boundary."""
        self._graphs.clear()

    def trace(self, fn: Callable, *sample: torch.Tensor | None) -> torch.nn.Module:
        """Trace symbolic batch axes and explicit tensor state."""
        from torch.fx.experimental.proxy_tensor import (
            make_fx,
        )

        traced = make_fx(
            fn,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
            decomposition_table=build_make_fx_decompositions(),
        )(*sample)
        return compile_lower(traced, self.compile_opts, {"cpp.simdlen": 0})

    def run(
        self,
        key: tuple,
        trace: Callable[[], torch.nn.Module],
        first: torch.Tensor,
        *inputs: torch.Tensor | None,
    ) -> Any:
        """Pass live task inputs through the cached derivative contract."""
        from torch._functorch import (
            config,
        )

        key = first.device, trace_precision(first.device), key
        graph = self._graphs.get(key)
        if graph is None:
            graph = trace()
            self._graphs[key] = graph
        # AOTAutograd may specialize lazily. A retained long-range pullback
        # needs each of its saved tensors for every subsequent invocation.
        with config.patch(donated_buffer=False):
            return graph(first, *inputs)
