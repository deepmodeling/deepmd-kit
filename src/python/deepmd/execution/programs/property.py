# SPDX-License-Identifier: LGPL-3.0-or-later
"""Invariant property heads on the physical rows of a CUDA descriptor."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.dpmodel.atomic_model.geometry import (
    extend_graph_aparam,
)
from deepmd.dpmodel.model.edge_transform_output import (
    reduce_atomic_outputs,
)
from deepmd.dpmodel.neighbor.graph import (
    frame_id_from_n_node,
)
from deepmd.execution.programs.compiler import (
    compile_lower,
    input_dtypes,
)
from deepmd.execution.programs.samples import (
    next_safe_prime,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )


class _Inputs(NamedTuple):
    descriptor: torch.Tensor
    atype: torch.Tensor
    live: torch.Tensor
    n_node: torch.Tensor
    fparam: torch.Tensor | None
    aparam: torch.Tensor | None


def evaluate_property(
    learned: torch.nn.Module,
    descriptor: torch.Tensor,
    graph: NeighborGraph,
    atype: torch.Tensor,
    live: torch.Tensor,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    *,
    request: frozenset[str] | None = None,
    compiler: CompiledRegion | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate a task's property head without differentiating physical coordinates."""
    aparam = extend_graph_aparam(aparam, graph.n_node, graph.n_local, atype.shape[0])
    inputs = _Inputs(descriptor, atype, live, graph.n_node, fparam, aparam)
    if compiler is None:
        return _readout(learned, inputs, request)
    return _compiled_readout(compiler, learned, inputs, request)


def _readout(
    learned: torch.nn.Module,
    inputs: _Inputs,
    request: frozenset[str] | None,
) -> dict[str, torch.Tensor]:
    """Use the same fitting, statistics and reduction as the graph lower."""
    descriptor, atype, live, n_node, fparam, aparam = inputs
    fitting = learned.fitting_net
    name = fitting.var_name
    if fparam is not None:
        fparam = fparam[frame_id_from_n_node(n_node, n_total=atype.shape[0])]
    value = fitting.call_graph(
        descriptor, atype, fparam=fparam, aparam=aparam, node_mask=live
    )
    result = learned._finalize_atomic_ret(value, live, atype)
    definition = learned.atomic_output_def()
    fields = definition.request(request, "property")
    if fields.reduced:
        result = reduce_atomic_outputs(
            result,
            definition,
            n_node,
            node_capacity=atype.shape[0],
        )
    if not fields.atomic:
        result.pop(name)
    return result


class _Readout(torch.nn.Module):
    """Expose only the fitting and statistics to a functional trace."""

    def __init__(
        self, learned: torch.nn.Module, request: frozenset[str] | None
    ) -> None:
        super().__init__()
        self.learned = learned
        self.request = request

    def forward(
        self,
        inputs: _Inputs,
    ) -> dict[str, torch.Tensor]:
        return _readout(self.learned, inputs, self.request)


def _compiled_readout(
    compiler: CompiledRegion,
    learned: torch.nn.Module,
    inputs: _Inputs,
    request: frozenset[str] | None,
) -> dict[str, torch.Tensor]:
    """Bind current branch parameters and statistics to the cached computation."""
    fitting, _ = compiler.readout_state(learned.fitting_net)
    state = {f"learned.fitting_net.{name}": value for name, value in fitting.items()}
    state["learned.out_bias"] = learned.out_bias
    state["learned.out_std"] = learned.out_std
    key = request, input_dtypes(*inputs)

    def trace() -> torch.nn.Module:
        region = _Readout(learned, request)
        names = tuple(state)

        def head(*args: torch.Tensor | None) -> dict[str, torch.Tensor]:
            values = _Inputs(*args[: len(inputs)])
            weights = dict(zip(names, args[len(inputs) :], strict=True))
            return torch.func.functional_call(
                region, weights, (values,), tie_weights=False
            )

        forbidden = {d for tensor in state.values() for d in tensor.shape}
        nf = next_safe_prime(5, forbidden)
        n = next_safe_prime(nf + 1, forbidden)
        sample = tuple(
            x.new_empty((size, *x.shape[1:]), requires_grad=x.requires_grad)
            if x is not None
            else None
            for x, size in zip(inputs, (n, n, n, nf, nf, n), strict=True)
        )
        return compile_lower(
            head,
            (*sample, *state.values()),
            device=inputs.descriptor.device,
            training=True,
        )

    return compiler.run(key, trace, *inputs, *state.values())
