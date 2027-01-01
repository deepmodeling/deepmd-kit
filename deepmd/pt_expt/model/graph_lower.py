# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared graph-lower model capability checks."""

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

from deepmd.dpmodel.model.base_model import (
    graph_model,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device,
    kernel_target,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
)


def graph_edge_dtype(model: Any, lower_kind: str) -> str:
    """Return the graph edge-vector dtype encoded by a deployment artifact.

    The dtype itself is the atomic model's capability, so compositions
    answer by aggregation instead of by a reach-in through a single
    ``.descriptor`` (a ``LinearEnergyAtomicModel`` has none). Only the
    lower-kind applicability -- which artifact kinds carry edge geometry at
    all -- is decided here.

    Parameters
    ----------
    model : Any
        Model exposing the atomic-model capability interface.
    lower_kind : str
        Concrete lower-forward schema.

    Returns
    -------
    str
        ``"float32"`` for the compact canonical lower, whose schema fixes it,
        and for a graph lower of a model that accepts it, otherwise
        ``"float64"``.
    """
    if lower_kind == CANONICAL_LOWER_KIND:
        return "float32"
    if lower_kind != "graph":
        return "float64"
    model = graph_model(model)
    if model_uses_ranked_graph(model):
        return model.atomic_model.ranked_edge_precision() or "float64"
    return str(model.atomic_model.graph_edge_dtype())


def model_supports_embedding(model: Any, *, declared: bool | None = None) -> bool:
    """Validate feature access against the selected head's embedding weights.

    An unmarked model exposes features when it selects the full graph. A
    snapshot retains that decision even if deployment limits the neighbors.
    """
    source = graph_model(model)
    if not source.mixed_types():
        return False
    if declared is None:
        return source.atomic_model.uses_graph_lower()
    if not isinstance(declared, bool):
        raise ValueError("Expected a boolean 'supports_embedding' in the model record.")
    return declared and source.atomic_model.supports_graph_lower()


def model_uses_ranked_graph(model: Any) -> bool:
    """Whether a selected neighborhood can be evaluated on graph edges."""
    atomic = graph_model(model).atomic_model
    return atomic.supports_ranked_graph() and model_uses_bounded_neighbors(model)


def model_uses_graph_lower(model: Any) -> bool:
    """Whether the public head and atomic model use a graph by default."""
    return (
        callable(getattr(type(model), "forward_ragged", None))
        and model.mixed_types()
        and model.atomic_model.uses_graph_lower()
    )


def model_uses_bounded_neighbors(model: Any) -> bool:
    """Resolve the physical neighborhood at the model boundary."""
    source = graph_model(model)
    return not (
        source.atomic_model.requires_full_neighbor_list()
        or model_uses_graph_lower(source)
    )


def resolve_eager_lower(model: Any, bounded: bool | None = None) -> str:
    """Check the recorded neighborhood against the eager model's interface.

    Both graph storage layouts use the ordinary graph for eager evaluation.
    Whether a model exposes that interface also depends on the output head
    and any wrapper around the atomic model.
    """
    if not bounded and model_uses_graph_lower(model):
        return "graph"
    if bounded is False:
        raise ValueError(f"{type(model).__name__} has no eager graph interface.")
    if graph_model(model).atomic_model.requires_full_neighbor_list():
        raise ValueError(
            f"{type(model).__name__} requires all neighbors within the cutoff "
            "and cannot be evaluated through the dense lower."
        )
    return "nlist"


def model_exports_graph_lower(model: Any) -> bool:
    """Return whether the model exposes the graph deployment ABI."""
    return bool(getattr(type(model), "graph_exportable", False)) and (
        model_uses_graph_lower(model) or model.atomic_model.supports_ranked_export()
    )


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
            from deepmd.pt_expt.kernels.fitting_routes import (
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
    exportable = model_exports_graph_lower(model)
    atomic = getattr(model, "atomic_model", None)
    if atomic is None:
        return CanonicalRoute(status=CanonicalStatus.FALLBACK)

    parts = atomic.fused_decomposition() if exportable else None
    if parts is not None and parts[0] is not None:
        descriptors = (parts[0].descriptor,)
    else:
        # A dense-only sibling can prevent graph export without removing
        # another term's requirement for a canonical evaluator.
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
        and target.type == "cuda"
        and bool(atomic.supports_canonical_graph())
        and model.get_dim_fparam() == 0
        and model.get_dim_aparam() == 0
        and not atomic.required_topologies()
    ):
        return CanonicalRoute(
            status=CanonicalStatus.SELECTED,
            evaluator="graph",
            device=target,
        )
    return CanonicalRoute(status=CanonicalStatus.FALLBACK)
