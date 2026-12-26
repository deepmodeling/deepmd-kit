# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared graph-lower model capability checks."""

import copy
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from dataclasses import (
    dataclass,
)
from enum import (
    Enum,
    auto,
)
from types import (
    EllipsisType,
    ModuleType,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.atomic_model import (
    DPPropertyAtomicModel,
)
from deepmd.pt_expt.kernels.utils import (
    cuda_train_level,
    hvp_method,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.train.compiled import (
        CompiledRegion,
    )


_outputs: ContextVar[frozenset[str] | None] = ContextVar(
    "training_outputs", default=None
)


@contextmanager
def training_outputs(request: frozenset[str] | None) -> Iterator[None]:
    """Limit one labeled forward to the fields consumed by its objective."""
    token = _outputs.set(request)
    try:
        yield
    finally:
        _outputs.reset(token)


@torch.compiler.assume_constant_result
def requested_outputs() -> frozenset[str] | None:
    """Return the active training fields or the full public contract."""
    return _outputs.get()


def select_outputs(
    prediction: dict[str, torch.Tensor], request: frozenset[str] | None
) -> dict[str, torch.Tensor]:
    """Limit both the traced return and the DDP roots to live objective outputs."""
    if request is None:
        return prediction
    return {
        key: value
        for key, value in prediction.items()
        if key in request or key in ("n_node", "mask", "_out_bias", "_out_std")
    }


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
    return str(model.atomic_model.graph_edge_dtype())


def model_uses_graph_lower(model: Any) -> bool:
    """Return whether a model's default lower uses ``NeighborGraph``.

    Parameters
    ----------
    model : Any
        Model exposing the atomic-model and descriptor capability interfaces.

    Returns
    -------
    bool
        ``True`` for mixed-type models with a public graph result translation
        and a graph-enabled atomic model.
    """
    # A wrapper may delegate attribute reads to a backbone with a different
    # input layout. The model itself must own the graph result translation.
    return (
        callable(getattr(type(model), "_translate_eager_call", None))
        and model.mixed_types()
        and model.atomic_model.uses_graph_lower()
    )


def model_exports_graph_lower(model: Any) -> bool:
    """Return whether the model exposes the graph deployment ABI."""
    return model_uses_graph_lower(model) and callable(
        getattr(type(model), "forward_lower_graph_exportable", None)
    )


class CompileScope(Enum):
    """Part of a graph evaluation eligible for symbolic tracing."""

    MODEL = auto()
    LONG_RANGE = auto()
    PROPERTY = auto()
    NONE = auto()


class TrainingEngine(NamedTuple):
    """Live components, selected CUDA output and independently compiled region."""

    parts: tuple[Any, Any]
    engine: ModuleType
    head: int
    scope: CompileScope

    def compile_region(
        self, model: torch.nn.Module, options: dict[str, Any] | None
    ) -> "CompiledRegion | None":
        """Bind the task-local region evaluated alongside the CUDA training kernel."""
        if self.scope is CompileScope.LONG_RANGE:
            from deepmd.pt_expt.train.long_range import (
                CompiledLongRange,
            )

            return CompiledLongRange(model, options)
        if self.scope is CompileScope.PROPERTY:
            from deepmd.pt_expt.train.property import (
                CompiledProperty,
            )

            return CompiledProperty(model, options)
        return None

    def evaluate(
        self,
        model: torch.nn.Module,
        graph: Any,
        atype: torch.Tensor,
        *,
        charge_spin: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        topologies: dict[str, Any] | None,
        spin: torch.Tensor | None,
        compute_virial: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run the resolved CUDA region with the current task's live inputs."""
        from deepmd.pt_expt.kernels.train import (
            evaluate,
        )

        return evaluate(
            model,
            self.parts,
            self.engine,
            graph,
            atype,
            charge_spin=charge_spin,
            fparam=fparam,
            aparam=aparam,
            topologies=topologies,
            spin=spin,
            request=requested_outputs(),
            head=self.head,
            compute_virial=compute_virial,
        )


def resolve_training_engine(
    model: Any,
    *,
    device: torch.device,
    do_atomic_virial: bool = False,
    spin: torch.Tensor | EllipsisType | None = ...,
    comm_dict: dict | None = None,
    second_derivatives: bool = False,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    topologies: dict[str, Any] | None = None,
) -> TrainingEngine | None:
    """Resolve the whole-model CUDA route for a task or an individual request.

    The training engine implements a parameter pullback of energy, forces,
    magnetic fields and frame virial. Higher coordinate derivatives and
    traced differentiable lowers use individual operators. Compilation
    planning omits the spin argument until a concrete batch is available.
    """
    if (
        not model.training
        or device.type != "cuda"
        or do_atomic_virial
        or comm_dict is not None
        or second_derivatives
        or hvp_method() == "exact"
        or cuda_train_level() != 2
        or torch.compiler.is_compiling()
        or get_proxy_mode() is not None
    ):
        return None
    atomic = model.atomic_model
    parts = atomic.fused_decomposition()
    if parts is None or parts[0] is None:
        return None
    learned, pair = parts
    desc, fitting = learned.descriptor, learned.fitting_net
    select = getattr(desc, "training_engine", None)
    is_property = isinstance(learned, DPPropertyAtomicModel)
    if spin is not ...:
        if (spin is not None) != learned.add_spin_ebd:
            return None
        if spin is not None and not spin.is_floating_point():
            return None
    if (
        select is None
        or not desc.training
        or not desc.uses_graph_lower()
        or (learned.add_spin_ebd and is_property)
        or learned.has_experts()
        or atomic.atom_exclude_types
        or atomic.pair_exclude_types
        or (not is_property and fitting.exclude_types)
        or (pair is not None and pair.pair_table.dtype != torch.float32)
        or (
            not is_property
            and not learned.has_long_range()
            and (fparam is not None or aparam is not None)
        )
        or (
            topologies is not None
            and topologies.keys() != set(learned.required_topologies())
        )
        or getattr(model, "_hessian_enabled", False)
    ):
        return None
    from deepmd.pt_expt.kernels.train import (
        Head,
        supports_invariant_head,
    )

    # Native storage precision follows the live module, including Module.to().
    weight = next(desc.parameters(), None)
    if weight is None or not weight.is_cuda or weight.dtype != torch.float32:
        return None
    engine = select()
    if learned.requires_l1() and not (
        getattr(engine, "SUPPORTS_L1", False) and desc.get_l1_channels() > 0
    ):
        return None
    if not engine.supports_descriptor(desc):
        return None
    if is_property:
        if pair is not None or learned.has_long_range():
            return None
        from deepmd.pt_expt.fitting.property_fitting import (
            PropertyFittingNet,
        )

        if not (
            isinstance(fitting, PropertyFittingNet)
            and not fitting.vacuum_ref
            and supports_invariant_head(fitting)
        ):
            return TrainingEngine(parts, engine, Head.DESCRIPTOR, CompileScope.PROPERTY)
        head = Head.PROPERTY
    else:
        if not engine.supports_energy(fitting):
            return None
        head = Head.ENERGY
    scope = CompileScope.LONG_RANGE if learned.has_long_range() else CompileScope.NONE
    weight = next(fitting.parameters(), None)
    if weight is None or not weight.is_cuda or weight.dtype != torch.float32:
        return None
    return TrainingEngine(parts, engine, head, scope)


def graph_reads_n_global(model: Any) -> bool:
    """Return whether a graph consumer normalizes by a global frame count."""
    return any(
        getattr(module, "requires_global_count", False) for module in model.modules()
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


class CanonicalCheck(NamedTuple):
    """An engine can require its selected route to preserve frozen model state."""

    status: CanonicalStatus
    reason: str | None = None
    required: bool = False


@dataclass(frozen=True)
class CanonicalRoute:
    """Resolved compact canonical evaluator and its deployment contract."""

    status: CanonicalStatus
    evaluator: str | None = None
    engine: ModuleType | None = None
    reason: str | None = None
    requires_source_csr: bool = True
    requires_reciprocal: bool = False
    uses_fitting_routes: bool = False
    runtime_constant_folding: bool = False
    required: bool = False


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
    target = None if device is None else torch.device(device)
    exportable = model_exports_graph_lower(model)
    atomic = getattr(model, "atomic_model", None)
    if atomic is None:
        return CanonicalRoute(CanonicalStatus.FALLBACK)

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
        check = engine.check_canonical(
            model, descriptor=descriptor, device=target, as_compressed=as_compressed
        )
        if check.status is CanonicalStatus.REJECTED:
            return CanonicalRoute(CanonicalStatus.REJECTED, reason=check.reason)
        if check.status is not CanonicalStatus.SELECTED:
            continue
        if not exportable:
            if check.required:
                return CanonicalRoute(
                    CanonicalStatus.REJECTED,
                    reason=f"Compressed {engine.NAME} requires a graph export interface.",
                )
            continue
        return CanonicalRoute(
            status=CanonicalStatus.SELECTED,
            evaluator=engine.NAME,
            engine=engine,
            required=check.required,
            requires_source_csr=bool(engine.requires_source_csr(model)),
            requires_reciprocal=bool(engine.requires_reciprocal(model)),
            uses_fitting_routes=bool(engine.USES_FITTING_ROUTES),
            runtime_constant_folding=bool(engine.RUNTIME_CONSTANT_FOLDING),
        )

    from deepmd.pt_expt.kernels.utils import (
        backend_device_type,
    )

    target_type = backend_device_type() if target is None else target.type
    if (
        exportable
        and target_type == "cuda"
        and bool(atomic.supports_canonical_graph())
        and model.get_dim_fparam() == 0
        and model.get_dim_aparam() == 0
        and not atomic.required_topologies()
    ):
        return CanonicalRoute(
            status=CanonicalStatus.SELECTED,
            evaluator="graph",
            engine=None,
            requires_source_csr=True,
            requires_reciprocal=False,
            uses_fitting_routes=False,
            runtime_constant_folding=False,
        )
    return CanonicalRoute(CanonicalStatus.FALLBACK)


def prepare_canonical_weights(
    model: Any,
    device: torch.device,
    *,
    route: CanonicalRoute | None = None,
) -> None:
    """Pack only the immutable weights consumed by the selected lower."""
    resolved = route or resolve_canonical_lower(model, device=device)
    if resolved.status is not CanonicalStatus.SELECTED:
        return
    if resolved.uses_fitting_routes:
        from deepmd.pt_expt.kernels.fitting_routes import (
            prepare_fitting_weights,
        )

        prepare_fitting_weights(model)
    if resolved.engine is not None and hasattr(resolved.engine, "prepare_weights"):
        resolved.engine.prepare_weights(model, device)


@torch.no_grad()
def canonical_trace_model(
    model: Any,
    *,
    device: torch.device | None = None,
) -> Any:
    """Resolve static descriptor weights before FX starts tracing tensor operations.

    An archive export owns an already prepared model. A direct trace of
    a live model needs an independent snapshot for the reference fold
    and the descriptor's evaluation-only projections.
    """
    route = resolve_canonical_lower(model, device=device)
    if (
        route.status is not CanonicalStatus.SELECTED
        or route.engine is None
        or not hasattr(route.engine, "prepare_weights")
    ):
        return model
    if getattr(route.engine, "weights_prepared", lambda _m: False)(model):
        return model
    tensor = next(model.parameters(), None)
    if tensor is None:
        tensor = next(model.buffers(), None)
    placement = tensor.device if tensor is not None else torch.device("cpu")
    snapshot = copy.deepcopy(model).cpu()
    snapshot.fold_vacuum_reference()
    learned, _ = snapshot.atomic_model.fused_decomposition()
    if hasattr(learned.descriptor, "prepare_cuda_freeze"):
        learned.descriptor.prepare_cuda_freeze()
    prepare_canonical_weights(snapshot, placement, route=route)
    return snapshot.to(placement)
