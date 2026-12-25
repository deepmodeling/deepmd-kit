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

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    _extend_graph_aparam,
)
from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    frame_id_from_n_node,
)
from deepmd.pt.utils.compile_compat import (
    next_safe_prime,
)
from deepmd.pt_expt.model.edge_transform_output import (
    reduce_atomic_outputs,
)
from deepmd.pt_expt.train.compiled import (
    CompiledRegion,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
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
) -> dict[str, torch.Tensor]:
    """Evaluate a task's property head without differentiating physical coordinates."""
    if aparam is not None and graph.n_local is not None and aparam.ndim == 3:
        aparam = _extend_graph_aparam(
            aparam, graph.n_node, graph.n_local, atype.shape[0]
        )
    inputs = _Inputs(descriptor, atype, live, graph.n_node, fparam, aparam)
    compiler = CompiledProperty.current()
    if compiler is None:
        return _readout(learned, inputs, request)
    return compiler.evaluate(learned, inputs, request)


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
        descriptor.to(get_xp_precision(torch, fitting.precision)),
        atype,
        fparam=fparam,
        aparam=aparam,
    )
    result = learned._finalize_atomic_ret(value, live, atype)
    if request is None or name in request:
        result = reduce_atomic_outputs(
            result,
            learned.atomic_output_def(),
            n_node,
            mask=result["mask"],
            node_capacity=atype.shape[0],
        )
    if request is not None and f"atom_{name}" not in request:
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


class CompiledProperty(CompiledRegion):
    """Compile an invariant head with independent node and frame axes."""

    def evaluate(
        self,
        learned: torch.nn.Module,
        inputs: _Inputs,
        request: frozenset[str] | None,
    ) -> dict[str, torch.Tensor]:
        """Bind current branch parameters and statistics to the cached computation."""
        fitting = learned.fitting_net
        prefix = "learned.fitting_net"
        state = dict(fitting.named_parameters(prefix=prefix))
        state.update(fitting.named_buffers(prefix=prefix))
        state["learned.out_bias"] = learned.out_bias
        state["learned.out_std"] = learned.out_std
        key = (
            id(fitting),
            fitting.var_name,
            fitting.dim_out,
            fitting.intensive,
            fitting.distinguish_types,
            inputs.descriptor.dtype,
            request,
            tuple(x is not None for x in inputs),
        )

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
            return self.trace(head, *sample, *state.values())

        return self.run(key, trace, *inputs, *state.values())
