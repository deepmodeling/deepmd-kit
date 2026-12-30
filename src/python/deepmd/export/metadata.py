# SPDX-License-Identifier: LGPL-3.0-or-later
"""Output, layout and communication records of a deployment program."""

from dataclasses import (
    asdict,
)
from enum import (
    Enum,
    auto,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)
from deepmd.execution.programs.contract import (
    CanonicalRoute,
    collect_common_graph_metadata,
)


class Communication(Enum):
    """Placement of cross-rank feature exchange in a deployment."""

    LOCAL = auto()
    MAIN = auto()
    SEPARATE = auto()


def communication(model: torch.nn.Module, lower_kind: str) -> Communication:
    """Choose the main halo ABI or a second border program for a distributed model."""
    atomic = model.atomic_model
    if not atomic.has_message_passing_across_ranks():
        return Communication.LOCAL
    if lower_kind == CANONICAL_LOWER_KIND or isinstance(model, NativeSpinModelBase):
        return Communication.MAIN
    if atomic.supports_edge_parallel():
        return Communication.SEPARATE
    return Communication.LOCAL


def archive_metadata(
    model: torch.nn.Module,
    *,
    lower_kind: str = "graph",
    canonical_route: CanonicalRoute | None = None,
    with_comm: bool = True,
) -> dict[str, Any]:
    """Bind the physical outputs, graph layout and communication inputs of a lower."""
    meta = collect_common_graph_metadata(model, lower_kind=lower_kind)
    # The output definition derives masks, reductions and derivatives from
    # the physical fitting variables when the archive is loaded.
    meta["fitting_output_defs"] = [
        field.serialize()
        for field in model.model_output_def().def_outp.get_data().values()
        if field.name != "mask"
    ]
    exchange = communication(model, lower_kind)
    meta["has_comm_artifact"] = with_comm and exchange is Communication.SEPARATE
    meta["graph_main_halo"] = exchange is Communication.MAIN
    meta["has_message_passing"] = bool(model.atomic_model.has_message_passing())
    # Single-rank external graphs can keep periodic images as independent
    # force rows. Message passing gathers their features from physical owners.
    meta["graph_reads_owner"] = (
        meta["bounded_neighbors"]
        and meta["has_message_passing"]
        and not meta["graph_reads_coord"]
    )

    if lower_kind == CANONICAL_LOWER_KIND:
        assert canonical_route is not None
        route = canonical_route
        meta["canonical_evaluator"] = route.evaluator
        meta["canonical_index_dtype"] = "auto"
        meta["canonical_index_storage"] = "byte_words"
        meta["canonical_requires_source_csr"] = route.requires_source_csr
        meta["canonical_requires_reciprocal"] = route.requires_reciprocal
        meta["canonical_has_long_range"] = route.readout is not None
        meta["graph_replicated_domain"] = route.slab is not None
        if route.slab is not None:
            if (
                route.readout is not None
                or not route.requires_source_csr
                or not meta["graph_main_halo"]
                or not meta.get("graph_reads_n_global")
            ):
                raise ValueError(
                    "Replicated neighborhoods require a short-range graph with "
                    "source CSR, halo inputs and a global atom count"
                )
            meta["canonical_slab"] = asdict(route.slab)

    return meta
