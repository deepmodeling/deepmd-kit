# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model and graph metadata shared by eager inference and export."""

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

from deepmd.config.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.dpmodel.common import (
    RESERVED_PRECISION_DICT,
)
from deepmd.dpmodel.model.base_model import (
    graph_model,
    model_output_kind,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelKind,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModel,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    needs_ranked_view,
)
from deepmd.dpmodel.serialization import (
    model_constants,
)
from deepmd.pt_expt.model.graph_lower import (
    CanonicalRoute,
    graph_edge_dtype,
    graph_neutral_requires_n_global,
    model_uses_bounded_neighbors,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
)


def collect_common_graph_metadata(
    model: torch.nn.Module,
    *,
    lower_kind: str,
) -> dict[str, Any]:
    """Bind the physical model interface to a live or exported lower."""
    model = graph_model(model)
    meta = model_constants(model)
    meta["output_kind"] = model_output_kind(model)
    meta["ntypes"] = len(meta["type_map"])
    meta["full_neighbor_list"] = model.atomic_model.requires_full_neighbor_list()
    meta["has_chg_spin_ebd"] = model.has_chg_spin_ebd()
    meta["has_default_chg_spin"] = meta["default_chg_spin"] is not None
    # Embedding-table row ranges let native runtimes check the state before
    # the condition reaches an unchecked gather.
    if meta["has_chg_spin_ebd"]:
        meta["chg_spin_table_ranges"] = [
            list(bounds) for bounds in CHARGE_STATE_TABLE_RANGES
        ]
    meta["lower_input_kind"] = lower_kind
    meta["bounded_neighbors"] = lower_kind == "nlist" or model_uses_bounded_neighbors(
        model
    )
    meta["graph_edge_dtype"] = graph_edge_dtype(model, lower_kind)
    if meta["is_spin"]:
        meta["ntypes_spin"] = model.spin.get_ntypes_spin()
        meta["use_spin"] = [bool(v) for v in model.spin.use_spin]
        if isinstance(model, NativeSpinModelKind):
            meta["spin_scheme"] = "native"
        elif isinstance(model, SpinModel):
            meta["spin_scheme"] = "deepspin"
            meta["virtual_scale"] = model.spin.get_virtual_scale_mask().tolist()
        else:
            raise TypeError(f"Unknown spin scheme for {type(model).__name__}.")
    atomic = model.atomic_model
    if lower_kind == "graph" and meta["bounded_neighbors"]:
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
        if needs_ranked_view(atomic):
            paired = meta.get("spin_scheme") == "deepspin"
            rounded = meta["graph_edge_dtype"] != meta["graph_coord_dtype"]
            meta["graph_selection_limit"] = int(atomic.get_nsel())
            meta["graph_reads_displacements"] = paired or rounded
            meta["graph_reads_sources"] = atomic.ranked_edge_precision() is None or (
                paired and rounded
            )
    if lower_kind != "nlist" and atomic.requires_global_count:
        meta["graph_reads_n_global"] = True
        meta["graph_neutral_requires_n_global"] = graph_neutral_requires_n_global(model)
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


class Communication(Enum):
    """Placement of cross-rank feature exchange in a deployment."""

    LOCAL = auto()
    MAIN = auto()
    SEPARATE = auto()


def communication(model: torch.nn.Module, lower_kind: str) -> Communication:
    """Choose the main halo ABI or a second border program for a distributed model."""
    model = graph_model(model)
    atomic = model.atomic_model
    if not atomic.has_message_passing_across_ranks():
        return Communication.LOCAL
    if lower_kind == CANONICAL_LOWER_KIND:
        return Communication.MAIN
    if isinstance(model, NativeSpinModelKind):
        return Communication.MAIN if lower_kind == "graph" else Communication.LOCAL
    if atomic.supports_edge_parallel() and (
        lower_kind == "graph" or atomic.dense_lower_supports_comm()
    ):
        return Communication.SEPARATE
    return Communication.LOCAL


def archive_metadata(
    model: torch.nn.Module,
    *,
    lower_kind: str = "nlist",
    canonical_route: CanonicalRoute | None = None,
    with_comm: bool = True,
) -> dict[str, Any]:
    """Bind the physical outputs, graph layout and communication inputs of a lower."""
    model = graph_model(model)
    meta = collect_common_graph_metadata(model, lower_kind=lower_kind)
    fitting_output_def = model.model_output_def().def_outp
    fitting_output_defs = []
    for vdef in fitting_output_def.get_data().values():
        # Keep metadata aligned with physical fitting outputs only.
        if vdef.name == "mask":
            continue
        fitting_output_defs.append(
            {
                "name": vdef.name,
                "shape": list(vdef.shape),
                "reducible": vdef.reducible,
                "r_differentiable": vdef.r_differentiable,
                "c_differentiable": vdef.c_differentiable,
                "atomic": vdef.atomic,
                # OutputVariableCategory is an IntEnum; force plain int for
                # deterministic JSON serialisation across Python versions.
                "category": int(vdef.category),
                "r_hessian": vdef.r_hessian,
                "magnetic": vdef.magnetic,
                "intensive": vdef.intensive,
            }
        )
    meta["nnei"] = sum(meta["sel"])
    meta["fitting_output_defs"] = fitting_output_defs
    exchange = communication(model, lower_kind)
    meta["has_comm_artifact"] = with_comm and exchange is Communication.SEPARATE
    meta["has_message_passing"] = bool(model.atomic_model.has_message_passing())
    if lower_kind != "nlist":
        meta["graph_main_halo"] = exchange is Communication.MAIN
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
