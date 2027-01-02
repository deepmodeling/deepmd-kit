# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)


def test_compiled_force_graph_excludes_scatter_reduce() -> None:
    import torch

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )
    from deepmd.execution.geometry.frames import (
        forward_graph,
    )
    from tests.cases.model_inputs.dpa4 import (
        single_block_config,
    )

    def identity_compiler(
        graph: torch.fx.GraphModule,
        /,
        *,
        device: torch.device,
        training: bool,
        direction_arg: int | None,
    ) -> torch.fx.GraphModule:
        return graph

    # Real compiled DPA4 force training must keep ScatterReduceBackward0 out of
    # the force-loss autograd graph, matching eager execution.
    cfg = single_block_config()
    cfg["descriptor"]["precision"] = "float32"
    cfg["fitting_net"]["precision"] = "float32"
    model = build(cfg).cpu().train(True)
    with torch.no_grad():
        for param in model.parameters():
            if param.abs().max() == 0:
                param.fill_(0.05)
    coord3 = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.2]]], dtype=torch.float64
    )
    atype3 = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    executor = ModelExecutor(model, compiler=identity_compiler)
    out_comp = forward_graph(
        model,
        coord3,
        atype=atype3,
        request=frozenset({"energy", "force"}),
        executor=executor,
    )
    visited: set[Any] = set()
    stack = [out_comp["force"].grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in visited:
            continue
        visited.add(node)
        assert "ScatterReduce" not in type(node).__name__
        for nxt, _ in node.next_functions:
            if nxt is not None:
                stack.append(nxt)
