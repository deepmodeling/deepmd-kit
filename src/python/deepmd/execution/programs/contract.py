# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input contracts, physical capabilities and compact graph deployment."""

from dataclasses import (
    dataclass,
    replace,
)
from enum import (
    Enum,
    auto,
)
from types import (
    ModuleType,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModelBase,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    needs_ranked_view,
)
from deepmd.dpmodel.precision import (
    RESERVED_PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
    model_constants,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    kernel_target,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)


def collect_common_graph_metadata(
    model: torch.nn.Module,
    *,
    lower_kind: str,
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
    meta["bounded_neighbors"] = model_uses_bounded_neighbors(model)
    meta["graph_edge_dtype"] = graph_edge_dtype(model, lower_kind)
    if meta["is_spin"]:
        meta["ntypes_spin"] = model.spin.get_ntypes_spin()
        if isinstance(model, NativeSpinModelBase):
            meta["spin_scheme"] = "native"
        elif isinstance(model, SpinModelBase):
            meta["spin_scheme"] = "deepspin"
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
        if needs_ranked_view(atomic):
            paired = meta.get("spin_scheme") == "deepspin"
            rounded = meta["graph_edge_dtype"] != meta["graph_coord_dtype"]
            meta["graph_selection_limit"] = int(atomic.get_nsel())
            meta["graph_reads_displacements"] = paired or rounded
            meta["graph_reads_sources"] = atomic.ranked_edge_precision() is None or (
                paired and rounded
            )
    if atomic.requires_global_count:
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


def graph_edge_dtype(model: Any, lower_kind: str) -> str:
    """Precision in which the deployed descriptor takes endpoint differences."""
    if lower_kind == CANONICAL_LOWER_KIND:
        return "float32"
    if model_uses_bounded_neighbors(model):
        return (
            model.atomic_model.ranked_edge_precision()
            or RESERVED_PRECISION_DICT[model.global_np_float_precision]
        )
    return str(model.atomic_model.graph_edge_dtype())


def model_supports_embedding(model: Any) -> bool:
    """Check that the selected learned term supplies all three embeddings."""
    from deepmd.dpmodel.model.expert_merge import (
        learned_atomic_models,
    )

    if model.has_spin() or not getattr(model, "embedding_enabled", True):
        return False
    atomic = model.atomic_model
    # A composition delegates to its first learned child. Its graph fitting
    # returns the input of the output layer, even with no hidden layers.
    # Token-level pretraining heads expose the descriptor alone.
    learned = learned_atomic_models(atomic)
    if not learned or not callable(
        getattr(type(learned[0].fitting_net), "call_graph", None)
    ):
        return False
    return (
        atomic.supports_ranked_graph()
        or atomic.requires_complete_frames()
        or (model.mixed_types() and atomic.uses_graph_lower())
    )


def model_supports_ragged_batches(model: Any) -> bool:
    """Keep training batches on their established sampling and loss axes."""
    return (
        getattr(model, "ragged_batches", False)
        and model.mixed_types()
        and model.atomic_model.uses_graph_lower()
    )


def model_exports_graph_lower(model: Any) -> bool:
    """Whether the selected head and its atomic implementation can be traced."""
    atomic = model.atomic_model
    if (
        not getattr(type(model), "graph_exportable", False)
        or not atomic.supports_graph_export()
    ):
        return False
    if model_uses_bounded_neighbors(model):
        return atomic.supports_ranked_graph() or atomic.requires_complete_frames()
    return atomic.uses_graph_lower()


def graph_neutral_requires_n_global(model: Any) -> bool:
    """Check the isolated-atom reference tables once when freezing a graph.

    A neutral singlet has zero intensive charge and spin. Its deviation
    from a charged or open-shell element reference still scales as 1/N.
    """
    for module in model.modules():
        if not getattr(module, "requires_global_count", False):
            continue
        reference = getattr(module, "reference_charge_spin", None)
        if (
            reference is not None
            and ((reference[:, 0] != 0) | (reference[:, 1] != 1)).any()
        ):
            return True
    return False


@dataclass(frozen=True)
class CUDAFreezeProfile:
    """Trace size and CUDA compiler settings for a prepared descriptor.

    Realizing long expressions early bounds the lifetime of intermediate
    tensors in the force and virial derivatives. Matrix product tuning is
    independent of this memory constraint.
    """

    sample_atoms: int = 7
    realize_opcount_threshold: int = 0
    autotune_gemm: bool = False


class CanonicalStatus(Enum):
    """Resolution outcome for compact canonical graph deployment."""

    SELECTED = auto()
    FALLBACK = auto()
    REJECTED = auto()


class ReadoutMode(Enum):
    """Long-range response coupled to the backbone or evaluated on its output."""

    FUSED = auto()
    COMPOSED = auto()


@dataclass(frozen=True)
class SlabBudget:
    """Short-range workspace bounds for a replicated neighborhood."""

    hops: int
    node_bytes: int
    fixed_bytes: int

    def __post_init__(self) -> None:
        if self.hops <= 0 or self.node_bytes <= 0 or self.fixed_bytes < 0:
            raise ValueError("Invalid replicated-domain workspace budget")


@dataclass(frozen=True, kw_only=True)
class CanonicalRoute:
    """Resolved compact canonical evaluator and its deployment contract."""

    status: CanonicalStatus
    evaluator: str | None = None
    engine: ModuleType | None = None
    reason: str | None = None
    requires_source_csr: bool = True
    requires_reciprocal: bool = False
    runtime_constant_folding: bool = False
    required: bool = False
    parts: tuple[Any, Any] | None = None
    device: torch.device | None = None
    readout: ReadoutMode | None = None
    fitting_networks: tuple[torch.nn.Module, ...] = ()
    slab: SlabBudget | None = None
    packed_weights: Any = None

    def prepare_weights(self, *, snapshot: bool) -> "CanonicalRoute":
        """Bind weights to this trace without modifying the live model."""
        if snapshot and self.fitting_networks:
            from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
                prepare_fitting_weights,
            )

            prepare_fitting_weights(self.fitting_networks)
        prepare = getattr(self.engine, "prepare_weights", None)
        if prepare is None:
            return self
        return replace(self, packed_weights=prepare(self, snapshot=snapshot))


def resolve_readout(
    module: torch.nn.Module,
    *,
    as_compressed: bool,
    fused: bool,
    composed: bool,
    vectors: bool,
    charge_input: bool,
) -> tuple[ReadoutMode, tuple[torch.nn.Module, ...]] | str:
    """Match the input features and coupling options of a selected engine."""
    if module.requires_l1() and not vectors:
        return "the readout requires Cartesian vector features"
    if module.uses_charge_spin() and not (as_compressed or charge_input):
        return (
            "the long-range module reads the charge state of each frame, "
            "which the compression of the whole model folds"
        )
    select = getattr(module, "canonical_readout", None)
    if select is None:
        return "the long-range module has no compact canonical operator"
    return select(fused=fused, composed=composed)


def resolve_canonical_lower(
    model: Any,
    *,
    device: torch.device | None = None,
    as_compressed: bool = False,
) -> CanonicalRoute:
    """Resolve whether and how a model runs on the compact canonical lower.

    Queries the descriptor's optional ``canonical_engine`` first so specialized
    fused engines decide selection, fallback, and explicit rejection in one
    place. When no engine claims or rejects the model, falls back to the
    generic ``"graph"`` canonical path for eligible CUDA graph models.

    Parameters
    ----------
    model : Any
        Model exposing the atomic-model capability interface.
    device : torch.device or None, optional
        Explicit deployment target device. ``None`` resolves against the
        configured backend device.
    as_compressed : bool, default: False
        Evaluate eligibility for the post-compression state of the model.

    Returns
    -------
    CanonicalRoute
        Selection status, evaluator name, optional engine module, rejection
        reason, and deployment flags.
    """
    target = backend_device(device)
    # A compact descriptor can serve several heads. The physical model must
    # own the tracing interface, including any wrapper transformations.
    can_trace = callable(getattr(type(model), "trace_canonical_graph", None))
    reason = None
    if not can_trace:
        reason = f"{type(model).__name__} has no compact canonical export interface"
    atomic = getattr(model, "atomic_model", None)
    if atomic is None or model_uses_bounded_neighbors(model):
        return CanonicalRoute(status=CanonicalStatus.FALLBACK, reason=reason)

    exportable = can_trace and model_exports_graph_lower(model)
    parts = atomic.fused_decomposition() if exportable else None
    if parts is not None and parts[0] is not None:
        descriptors = (parts[0].descriptor,)
    else:
        # A term can require canonical execution even when the entire
        # composition cannot use the fused evaluator.
        descriptors = (
            term
            for term in atomic.modules()
            if as_compressed or getattr(term, "compress", False)
        )
    for descriptor in descriptors:
        select = getattr(descriptor, "canonical_engine", None)
        if not callable(select):
            continue
        engine = select()
        with kernel_target(target):
            check = engine.check_canonical(
                model,
                parts=parts,
                descriptor=descriptor,
                device=target,
                as_compressed=as_compressed,
            )
        if check.status is CanonicalStatus.REJECTED:
            return check
        if check.status is not CanonicalStatus.SELECTED:
            reason = reason or check.reason
            continue
        if not exportable:
            if check.required:
                return CanonicalRoute(
                    status=CanonicalStatus.REJECTED,
                    reason=f"Compressed {engine.NAME} requires a graph export interface.",
                )
            continue
        return replace(
            check,
            evaluator=engine.NAME,
            engine=engine,
            parts=parts,
            device=target,
            runtime_constant_folding=bool(engine.RUNTIME_CONSTANT_FOLDING),
        )

    if (
        exportable
        and is_nvidia(target)
        and bool(atomic.supports_canonical_graph())
        and model.get_dim_fparam() == 0
        and model.get_dim_aparam() == 0
        and not atomic.required_topologies()
    ):
        return CanonicalRoute(
            status=CanonicalStatus.SELECTED,
            evaluator="graph",
            device=target,
            reason=reason,
        )
    return CanonicalRoute(status=CanonicalStatus.FALLBACK, reason=reason)
