# SPDX-License-Identifier: LGPL-3.0-or-later
"""Output, layout and communication records of a deployment program."""

import logging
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
from deepmd.execution.geometry.communication import (
    supports_exchange,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
)
from deepmd.execution.programs.archive import (
    COMPACT_INDEX_LAYOUT,
)
from deepmd.execution.programs.contract import (
    CanonicalRoute,
    collect_common_graph_metadata,
)

log = logging.getLogger(__name__)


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
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Bind the physical outputs, graph layout and communication inputs of a lower."""
    meta = collect_common_graph_metadata(model, lower_kind=lower_kind)
    # The fitting variables determine all response shapes and reductions.
    output_def = model.model_output_def()
    meta["fitting_output_defs"] = [
        field.serialize()
        for field in output_def.def_outp.values()
        if field.name != "mask"
    ]
    exchange = communication(model, lower_kind)
    if exchange is Communication.SEPARATE and not with_comm:
        exchange = Communication.LOCAL
    # Fused engines own their exchange. Generic programs need the operator
    # on the target even when tracing takes place on the CPU.
    if exchange is not Communication.LOCAL and lower_kind != CANONICAL_LOWER_KIND:
        target = backend_device(device)
        if not supports_exchange(target, compact=exchange is Communication.MAIN):
            log.warning(
                "The loaded operators do not support feature exchange on %s. "
                "Exporting a single-domain model.",
                target,
            )
            exchange = Communication.LOCAL
    meta["has_comm_artifact"] = exchange is Communication.SEPARATE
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
        meta.update(COMPACT_INDEX_LAYOUT)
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
