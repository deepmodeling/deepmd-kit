# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inductor compilation of live tensor programs and batched Hessian pullbacks."""

from typing import (
    Any,
)

import torch

from deepmd.execution.programs.compat import (
    configure_inductor,
)


class _HessianLower(torch.nn.Module):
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
            _HessianLower(pullback, 0), dynamic=True, fullgraph=True, options=options
        )

    def forward(self, *inputs: torch.Tensor | None) -> dict[str, torch.Tensor]:
        i = self.direction_arg
        values, tape = self.prepare(*inputs[:i], *inputs[i + 1 :])
        directions = inputs[i]
        assert directions is not None
        width = directions.shape[0]
        block_size = 32
        # A training backward retains all direction-dependent intermediates.
        # During evaluation only the current projection needs to stay live.
        if torch.is_grad_enabled() or width <= block_size:
            values.update(self.project(directions, *tape))
            return values

        # Inductor specializes the vmap batch size. Pad the final block to
        # avoid recompiling the pullback for each Cartesian remainder.
        products = []
        for block in directions.split(block_size):
            if block.shape[0] < block_size:
                block = torch.nn.functional.pad(
                    block, (0, 0, 0, 0, 0, 0, 0, block_size - block.shape[0])
                )
            products.append(self.project(block, *tape)["hessian"])
        values["hessian"] = torch.cat(products, dim=-1)[..., :width]
        return values


def compile_inductor(
    traced_lower: torch.fx.GraphModule,
    *,
    device: torch.device,
    training: bool,
    direction_arg: int | None = None,
) -> torch.nn.Module:
    """Compile a traced lower with differentiable geometry and dynamic strides."""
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
        else _HessianLower(traced_lower, direction_arg)
    )
    return torch.compile(
        lower,
        backend="inductor",
        fullgraph=direction_arg is not None,
        dynamic=True,
        options=inductor_options,
    )
