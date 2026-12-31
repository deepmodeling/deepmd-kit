# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input contracts, physical capabilities and compact graph deployment."""

from collections.abc import (
    Iterator,
)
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
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Self,
)

import torch

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.precision import (
    RESERVED_PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)
from deepmd.execution.geometry.communication import (
    supports_exchange,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    kernel_target,
)
from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
    canonical_index_bytes,
    canonical_index_dtype,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

if TYPE_CHECKING:
    from deepmd.execution.bindings.atomic_model import (
        BaseAtomicModel,
        DPAtomicModel,
        InnerPotential,
    )


class ModelParts(NamedTuple):
    """A learned backbone and readouts with an optional additive pair potential.

    The atomic model decides whether the composition preserves the node axis,
    type mapping, cutoff and coefficients required for joint evaluation.
    """

    learned: "DPAtomicModel"
    pair: "InnerPotential | None"

    @classmethod
    def resolve(cls, atomic: "BaseAtomicModel") -> Self | None:
        """Select a single learned term without losing the parent model's masks."""
        parts = atomic.fused_decomposition()
        if parts is None or parts[0] is None:
            return None
        return cls(*parts)

    def feature_error(self, *, vectors: bool, charge_input: bool) -> str | None:
        """Check the features and conditions consumed across the readout boundary."""
        module = self.learned.long_range
        if module is None:
            return None
        if self.learned.requires_l1() and not vectors:
            return "the readout requires Cartesian vector features"
        if not charge_input and module.uses_charge_spin():
            return (
                "this readout requires a fixed charge state. Compress the full model "
                "to fold the state into the model constants"
            )
        return None


class CanonicalInputs(NamedTuple):
    """Tensor slots of a compact program in deployment order.

    Optional inputs occupy no slot when absent. Long-range evaluation and
    halo exchange share one communicator even when both are active.
    """

    atype: torch.Tensor
    n_node: torch.Tensor
    n_local: torch.Tensor
    source: torch.Tensor
    edge_vec: torch.Tensor
    destination_row_ptr: torch.Tensor
    source_row_ptr: torch.Tensor
    source_order: torch.Tensor
    spin: torch.Tensor | None = None
    charge_spin: torch.Tensor | None = None
    coord: torch.Tensor | None = None
    communicator: torch.Tensor | None = None
    box: torch.Tensor | None = None
    halo_send: torch.Tensor | None = None
    halo_swaps: torch.Tensor | None = None
    n_global: torch.Tensor | None = None

    @classmethod
    def from_graph(
        cls,
        graph: CanonicalGraph | NeighborGraph,
        *,
        atype: torch.Tensor,
        **conditions: torch.Tensor | None,
    ) -> "CanonicalInputs":
        """Bind a compact graph or a destination-major trace sample."""
        if isinstance(graph, CanonicalGraph):
            source = graph.source
        else:
            if (
                graph.n_local is None
                or graph.destination_row_ptr is None
                or graph.source_row_ptr is None
                or graph.source_order is None
            ):
                raise ValueError(
                    "A compact graph sample requires n_local and both CSR views."
                )
            source = graph.edge_index[0].to(canonical_index_dtype(atype.numel()))
        return cls(
            atype=atype,
            n_node=graph.n_node,
            n_local=graph.n_local,
            source=canonical_index_bytes(source),
            edge_vec=graph.edge_vec,
            destination_row_ptr=graph.destination_row_ptr,
            source_row_ptr=graph.source_row_ptr,
            source_order=graph.source_order,
            **conditions,
        )

    def named_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield the names and tensors carried by the selected program."""
        for name, value in zip(self._fields, self, strict=True):
            if value is not None:
                yield name, value

    def tensor_args(self) -> tuple[torch.Tensor, ...]:
        """Flatten the active slots at the program call boundary."""
        return tuple(value for value in self if value is not None)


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
    from deepmd.dpmodel.atomic_model.linear_atomic_model import (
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
        or model.can_use_full_neighbors()
    )


def model_supports_ragged_batches(model: Any) -> bool:
    """Keep training batches on their established sampling and loss axes."""
    return getattr(model, "ragged_batches", False) and model.can_use_full_neighbors()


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
    return model.can_use_full_neighbors()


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
    """Readout computed inside a backbone operator or on its feature outputs."""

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
    engine: ModuleType | None = None
    reason: str | None = None
    requires_source_csr: bool = True
    requires_reciprocal: bool = False
    runtime_constant_folding: bool = False
    required: bool = False
    parts: ModelParts | None = None
    device: torch.device | None = None
    fitting: ReadoutMode = ReadoutMode.FUSED
    readout: ReadoutMode | None = None
    fitting_networks: tuple[torch.nn.Module, ...] = ()
    slab: SlabBudget | None = None
    packed_weights: Any = None

    @property
    def evaluator(self) -> str | None:
        """Name the selected computation in the deployment record."""
        if self.status is not CanonicalStatus.SELECTED:
            return None
        return "graph" if self.engine is None else self.engine.NAME

    def prepare_weights(self, *, snapshot: bool) -> "CanonicalRoute":
        """Bind packed weights when the selected engine supplies a packer."""
        prepare = getattr(self.engine, "prepare_weights", None)
        if prepare is None:
            return self
        return replace(self, packed_weights=prepare(self, snapshot=snapshot))


def resolve_readout(
    parts: ModelParts,
    *,
    as_compressed: bool,
    fused: bool,
    composed: bool,
    vectors: bool,
    charge_input: bool,
) -> tuple[ReadoutMode, tuple[torch.nn.Module, ...]] | str:
    """Match the input features and coupling options of a selected engine."""
    error = parts.feature_error(
        vectors=vectors, charge_input=as_compressed or charge_input
    )
    if error is not None:
        return error
    select = getattr(parts.learned.long_range, "canonical_readout", None)
    if select is None:
        return "the long-range module has no compact canonical operator"
    return select(fused=fused, composed=composed)


def resolve_canonical_lower(
    model: Any,
    *,
    device: torch.device | None = None,
    as_compressed: bool = False,
    live: bool = False,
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
    live : bool, default: False
        Select only engines that can run the current weights directly, without
        changing the neighborhood, folding parameters or tracing the model.

    Returns
    -------
    CanonicalRoute
        Selection status, evaluator name, optional engine module, rejection
        reason, and deployment flags.
    """
    target = backend_device(device)
    # A compact descriptor can serve several heads. The enclosing model
    # owns the output transformations even when a native engine needs no FX.
    interface = "_evaluate_canonical_graph" if live else "trace_canonical_graph"
    can_evaluate = callable(getattr(type(model), interface, None))
    reason = None
    if not can_evaluate and not live:
        reason = f"{type(model).__name__} has no compact canonical export interface"
    atomic = getattr(model, "atomic_model", None)
    if atomic is None or model_uses_bounded_neighbors(model):
        return CanonicalRoute(status=CanonicalStatus.FALLBACK, reason=reason)

    parts = ModelParts.resolve(atomic) if can_evaluate else None
    if parts is not None:
        descriptors = (parts.learned.descriptor,)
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
                live=live,
            )
        if check.status is CanonicalStatus.REJECTED:
            return check
        if check.status is not CanonicalStatus.SELECTED:
            reason = reason or check.reason
            continue
        if not can_evaluate:
            if check.required:
                return CanonicalRoute(
                    status=CanonicalStatus.REJECTED,
                    reason=f"Compressed {engine.NAME} requires a compact graph interface.",
                )
            continue
        return replace(
            check,
            engine=engine,
            parts=parts,
            device=target,
            runtime_constant_folding=bool(engine.RUNTIME_CONSTANT_FOLDING),
        )

    if (
        not live
        and can_evaluate
        and model_exports_graph_lower(model)
        and is_nvidia(target)
        and bool(atomic.supports_canonical_graph())
        and model.get_dim_fparam() == 0
        and model.get_dim_aparam() == 0
        and not atomic.required_topologies()
    ):
        if atomic.has_message_passing_across_ranks() and not supports_exchange(
            target, compact=True
        ):
            return CanonicalRoute(
                status=CanonicalStatus.FALLBACK,
                reason=f"The compact graph requires border exchange on {target}.",
            )
        return CanonicalRoute(
            status=CanonicalStatus.SELECTED,
            device=target,
            reason=reason,
        )
    return CanonicalRoute(status=CanonicalStatus.FALLBACK, reason=reason)
