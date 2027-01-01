# SPDX-License-Identifier: LGPL-3.0-or-later
"""Invariant property heads on the physical rows of a CUDA descriptor."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

from deepmd.dpmodel.composition.evaluation.reduction import (
    reduce_atomic_outputs,
)
from deepmd.dpmodel.neighbor.local.graph import (
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    extend_graph_aparam,
)
from deepmd.execution.binding.samples import (
    next_safe_prime,
)
from deepmd.execution.compile.capture import (
    TensorProgram,
)
from deepmd.execution.compile.state import (
    StateSlot,
    bind_state,
    slot_values,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.execution.compile.capture import (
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
        result, _ = reduce_atomic_outputs(
            result,
            definition,
            n_node,
            node_capacity=atype.shape[0],
        )
    if not fields.atomic and name in result:
        result.pop(name)
    return result


def _compiled_readout(
    compiler: CompiledRegion,
    learned: torch.nn.Module,
    inputs: _Inputs,
    request: frozenset[str] | None,
) -> dict[str, torch.Tensor]:
    """Bind current branch parameters and statistics to the cached computation."""
    fitting_slots, _ = compiler.readout_slots(learned.fitting_net)
    slots = (
        *fitting_slots,
        StateSlot("out_bias", learned._buffers, "out_bias"),
        StateSlot("out_std", learned._buffers, "out_std"),
    )
    state = slot_values(slots)

    def trace() -> TensorProgram:
        def head(*args: torch.Tensor | None) -> dict[str, torch.Tensor]:
            values = _Inputs(*args[: len(_Inputs._fields)])
            with bind_state(slots, args[len(_Inputs._fields) :]):
                return _readout(learned, values, request)

        forbidden = {d for tensor in state for d in tensor.shape if d > 1}
        forbidden.update(
            d for x in inputs if x is not None for d in x.shape[1:] if d > 1
        )
        ntypes = learned.get_ntypes()
        if ntypes > 1:
            forbidden.add(ntypes)
        nf = next_safe_prime(5, forbidden)
        n = next_safe_prime(nf + 1, forbidden)
        sample = tuple(
            x.new_zeros((size, *x.shape[1:])) if x is not None else None
            for x, size in zip(inputs, (n, n, n, nf, nf, n), strict=True)
        )
        return TensorProgram(
            head,
            (*sample, *state),
            joint=True,
        )

    return compiler.run((request,), trace, *inputs, *state)
