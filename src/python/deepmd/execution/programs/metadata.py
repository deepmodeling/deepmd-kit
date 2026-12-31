# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph inputs, outputs and communication for live and exported programs."""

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

from deepmd.dpmodel.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModelBase,
)
from deepmd.dpmodel.precision import (
    RESERVED_PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
    model_constants,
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
    graph_edge_dtype,
    model_supports_embedding,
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


def input_metadata(
    model: torch.nn.Module,
    *,
    lower_kind: str = "graph",
) -> dict[str, Any]:
    """Bind the physical model interface to a live or exported lower."""
    meta = model_constants(model)
    meta["supports_embedding"] = model_supports_embedding(model)
    meta["ntypes"] = len(meta["type_map"])
    meta["full_neighbor_list"] = model.atomic_model.requires_full_neighbor_list()
    meta["has_default_chg_spin"] = meta["default_chg_spin"] is not None
    # Embedding-table row ranges let native runtimes check the state before
    # the condition reaches an unchecked gather.
    if meta["has_chg_spin_ebd"]:
        meta["chg_spin_table_ranges"] = [
            list(bounds) for bounds in CHARGE_STATE_TABLE_RANGES
        ]
    meta["lower_input_kind"] = lower_kind
    meta["graph_edge_dtype"] = graph_edge_dtype(model, lower_kind)
    if meta["is_spin"]:
        meta["ntypes_spin"] = model.spin.get_ntypes_spin()
        if isinstance(model, NativeSpinModelBase):
            meta["spin_scheme"] = "native"
        elif isinstance(model, SpinModelBase):
            meta["spin_scheme"] = "deepspin"
            meta["virtual_site_wrap"] = model.atomic_model.uses_multihop_geometry()
            meta["virtual_scale"] = model.spin.get_virtual_scale_mask().tolist()
        else:
            raise TypeError(f"Unknown spin scheme for {type(model).__name__}.")
    atomic = model.atomic_model
    if meta["bounded_neighbors"]:
        # A descriptor rounds each endpoint before subtraction. A mixed
        # consumer needs the source images to perform each rounding itself.
        # A virtual pair always has separate physical strain displacements.
        meta["graph_coord_dtype"] = RESERVED_PRECISION_DICT[
            model.global_np_float_precision
        ]
        meta["graph_reads_coord"] = atomic.requires_complete_frames()
        if meta["graph_reads_coord"]:
            meta["min_frame_size"] = atomic.min_frame_size()
            meta["max_frame_size"] = atomic.max_frame_size()
        if "graph_selection_limit" in meta:
            paired = meta.get("spin_scheme") == "deepspin"
            rounded = meta["graph_edge_dtype"] != meta["graph_coord_dtype"]
            meta["graph_reads_displacements"] = paired or rounded
            meta["graph_reads_sources"] = atomic.ranked_edge_precision() is None or (
                paired and rounded
            )
    if atomic.requires_global_count:
        meta["graph_reads_n_global"] = True
        meta["graph_neutral_requires_n_global"] = atomic.neutral_requires_global_count
    # Feeders apply model-level pair exclusions before invoking the lower.
    # Descriptor-level exclusions are part of the traced program.
    meta["pair_exclude_types"] = [
        [int(ti), int(tj)] for ti, tj in atomic.get_pair_exclude_types()
    ]
    # Topologies the lower reads beside the neighbor graph, and the parameters
    # they are built with; absent when the model reads none.
    topologies = atomic.required_topologies()
    if topologies:
        meta["topologies"] = list(topologies)
        meta["topology_params"] = atomic.topology_params()
    return meta


def program_metadata(
    model: torch.nn.Module,
    *,
    canonical_route: CanonicalRoute | None = None,
    with_comm: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Bind the physical outputs, graph layout and communication inputs of a lower."""
    lower_kind = "graph" if canonical_route is None else CANONICAL_LOWER_KIND
    meta = input_metadata(model, lower_kind=lower_kind)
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

    if canonical_route is not None:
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
