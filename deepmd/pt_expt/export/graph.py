# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trace ordinary neighbor graphs and their coordinate and spin derivatives."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    BorderPlan,
)
from deepmd.pt_expt.neighbor.csr import (
    validate_graph_csr_for_export,
)

if TYPE_CHECKING:
    import torch

    from deepmd.pt_expt.export.inputs import (
        TraceInputs,
    )


def trace_graph(
    model: torch.nn.Module,
    inputs: TraceInputs,
    *,
    do_atomic_virial: bool = False,
) -> torch.fx.GraphModule:
    """Trace the public graph calculation in the input order of the archive.

    Both the ordinary and compact border exchanges return gradients to the
    owners. Only a separate host program receives pointer-based exchange
    arrays. Main-program halos use a node list and swap descriptors.
    """
    sample = inputs.fields
    validate_graph_csr_for_export(
        sample["edge_index"].value,
        sample["edge_mask"].value,
        sample["destination_order"].value,
        sample["destination_row_ptr"].value,
        sample["source_order"].value,
        sample["source_row_ptr"].value,
        sample["atype"].value.shape[0],
        destination_sorted=True,
    )

    def lower(*values: torch.Tensor | None) -> dict[str, torch.Tensor]:
        arguments = inputs.named(values)
        comm = None
        if inputs.exchange_names:
            comm = {name: arguments.pop(name) for name in inputs.exchange_names}
        elif "halo_send" in arguments:
            comm = BorderPlan(
                send_nodes=arguments.pop("halo_send"),
                swaps=arguments.pop("halo_swaps"),
                communicator=arguments.pop("communicator"),
            )
        topologies = arguments.pop("topologies", {})
        n_global = arguments.pop("n_global", None)
        return GraphInputs(**arguments).evaluate(
            model,
            topologies,
            destination_sorted=True,
            do_atomic_virial=do_atomic_virial,
            comm_dict=comm,
            n_global=n_global,
        )

    return make_fx(lower, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
        *inputs.args
    )
