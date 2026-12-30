# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symbolic derivative graph lowering and Inductor compilation."""

from __future__ import (
    annotations,
)

from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.cache import (
    BoundedCache,
)
from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
    flatten_topologies,
)
from deepmd.execution.programs.fx import (
    differentiable_graph,
    graph_decompositions,
)
from deepmd.execution.runtime.precision import (
    training_dtype,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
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
    *,
    device: torch.device,
    training: bool,
    direction_arg: int | None = None,
) -> torch.nn.Module:
    """Compile a traced lower with differentiable geometry and dynamic strides."""
    from deepmd.execution.programs.compat import (
        configure_inductor,
    )

    traced_lower = differentiable_graph(traced_lower)
    inductor_options = configure_inductor()
    if direction_arg is not None:
        # Reductions over the direction axis gather through atom indices.
        # A tiled reduction can issue out-of-range indirect loads on its
        # partial tile. Persistent kernels keep the short reduction intact.
        inductor_options["triton.persistent_reductions"] = True
    # Dynamic edge-to-frame reductions use scalar indices that Inductor's
    # CPU vectorizer cannot lower as a vector scatter.
    inductor_options["cpp.simdlen"] = 0
    if device.type == "cpu":
        if training:
            # Peak-memory scheduling can read a node gradient after its zero
            # fill but before index_add accumulates the edge contributions.
            inductor_options["reorder_for_peak_memory"] = False
        if direction_arg is not None:
            # With a fixed single thread, CPU Inductor can fuse the read of a
            # batched scatter result with its zero fill, before the accumulation.
            # Dynamic threading keeps scatter-add as an ordered ATen reduction.
            inductor_options["cpp.dynamic_threads"] = True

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

    def __init__(self) -> None:
        self._graphs: BoundedCache[tuple, torch.nn.Module] = BoundedCache()
        self._readout: torch.nn.Module | None = None
        self._slots: list[tuple[str, torch.nn.Module, str]] = []
        self._parameter_names: tuple[str, ...] = ()

    def readout_state(
        self, module: torch.nn.Module
    ) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
        """Bind named slots once and read their current tensors on each call.

        Keeping the owning modules allows bias replacement and resharding to
        update existing traces. A different readout requires a separate trace.
        """
        if module is not self._readout:
            self.clear()
            self._slots.clear()
            self._parameter_names = tuple(name for name, _ in module.named_parameters())
            buffers = (name for name, _ in module.named_buffers())
            for name in chain(self._parameter_names, buffers):
                path, _, slot = name.rpartition(".")
                self._slots.append((name, module.get_submodule(path), slot))
            self._readout = module
        state = {name: getattr(owner, slot) for name, owner, slot in self._slots}
        return state, self._parameter_names

    def clear(self) -> None:
        """Release compiled training graphs at the precision boundary."""
        self._graphs.clear()

    def trace(
        self, fn: Callable, first: torch.Tensor, *sample: torch.Tensor | None
    ) -> torch.nn.Module:
        """Trace symbolic batch axes and explicit tensor state."""
        from torch.fx.experimental.proxy_tensor import (
            make_fx,
        )

        traced = make_fx(
            fn,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
            decomposition_table=graph_decompositions(),
        )(first, *sample)
        return compile_lower(traced, device=first.device, training=True)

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

        from deepmd.execution.programs.compat import (
            live_graph_tracing,
        )

        key = first.device, trace_precision(first.device), key
        graph = self._graphs.get(key)
        # AOTAutograd may specialize lazily. A retained long-range pullback
        # needs each of its saved tensors for every subsequent invocation.
        with live_graph_tracing, config.patch(donated_buffer=False):
            if graph is not None:
                return graph(first, *inputs)
            graph = trace()
            result = graph(first, *inputs)
        self._graphs[key] = graph
        return result
