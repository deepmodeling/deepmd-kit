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
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Self,
)

import torch

from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.execution.exchange.local import (
    supports_exchange,
)
from deepmd.execution.runtime.target import (
    backend_device,
    is_nvidia,
    kernel_target,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.terms.inner_potential import (
        InnerPotential,
    )
    from deepmd.dpmodel.composition.terms.learned import (
        DPAtomicModel,
    )
    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )


def has_portable_long_range(long_range: Any) -> bool:
    """Check the equations of the complete interaction before specializing it."""
    from deepmd.dpmodel.long_range import (
        LatentChargeLongRange,
        LESKernel,
        SOGKernel,
    )
    from deepmd.dpmodel.long_range.charge_net import (
        LatentChargeFitting,
    )

    return (
        type(long_range) is LatentChargeLongRange
        and type(long_range.charge_net) is LatentChargeFitting
        and type(long_range.kernel) in (LESKernel, SOGKernel)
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


def model_supports_ragged_batches(model: Any) -> bool:
    """Keep training batches on their established sampling and loss axes."""
    return getattr(model, "ragged_batches", False) and model.can_use_full_neighbors()


def can_export_selected_graph(model: Any) -> bool:
    """Whether the selected head and its atomic implementation can be traced."""
    atomic = model.atomic_model
    if (
        not getattr(type(model), "graph_exportable", False)
        or not atomic.supports_graph_export()
    ):
        return False
    if model_uses_bounded_neighbors(model):
        return atomic.supports_ranked_neighbors() or atomic.requires_complete_frames()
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
    from deepmd.execution.compile.capture import (
        has_module_hooks,
    )
    from deepmd.execution.kernels.readout.fitting import (
        fitting_rejection,
    )
    from deepmd.execution.kernels.readout.long_range import (
        MAX_CHANNELS,
        MAX_GAUSSIANS,
        MAX_ORDER,
        kernel_eligible,
        op_available,
    )

    error = parts.feature_error(
        vectors=vectors, charge_input=as_compressed or charge_input
    )
    if error is not None:
        return error
    module = parts.learned.long_range
    if not has_portable_long_range(module) or has_module_hooks(*module.modules()):
        return "the latent-charge module uses custom components or module hooks"
    if module.periodic and module.k_grid_mode != "pme":
        return "Explicit reciprocal sums require the ordinary graph."
    if not (
        kernel_eligible(module.kernel)
        and module.charge_net.dim_out <= MAX_CHANNELS
        and module.pme_order <= MAX_ORDER
        and module.charge_net.numb_fparam == 0
        and module.charge_net.numb_aparam == 0
    ):
        return (
            "the latent-charge operator requires LES or SOG with up to "
            f"{MAX_GAUSSIANS} Gaussians, at most {MAX_CHANNELS} charge "
            f"channels, B-spline order at most {MAX_ORDER}, and a charge "
            "network without frame or atomic parameters"
        )
    if fused:
        reason = fitting_rejection(module.charge_net, gated=False)
        if reason is None:
            return ReadoutMode.FUSED, (module.charge_net,)
        if not composed:
            return (
                "the fused long-range operator cannot use this charge "
                f"network: {reason}"
            )
    elif not composed:
        return "the loaded library lacks the required fused long-range operator"
    if not op_available():
        return "the loaded library lacks the latent-charge operator"
    return ReadoutMode.COMPOSED, ()


def resolve_canonical_lower(
    model: Any,
    *,
    device: torch.device | None = None,
    as_compressed: bool = False,
    live: bool = False,
) -> CanonicalRoute:
    """Resolve whether and how a model runs on the compact canonical lower.

    Check each matching compact descriptor kernel before considering
    the generic graph evaluator for eligible CUDA models.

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
        Preserve the live model's geometry and reciprocal-space method. A
        compact input can still supply the ordinary graph implementation.

    Returns
    -------
    CanonicalRoute
        Selection status, evaluator name, optional engine module, rejection
        reason, and deployment flags.
    """
    target = backend_device(device)
    # A compact descriptor can serve several heads. The enclosing model
    # owns the output transformations even when a native engine needs no FX.
    from deepmd.dpmodel.composition.evaluation.selection import (
        BUILTIN_MODELS,
        EnergyModel,
    )

    can_evaluate = type(model) in BUILTIN_MODELS and isinstance(model, EnergyModel)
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
    from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
        DescrptDPA4C,
    )

    for descriptor in descriptors:
        if type(descriptor) is not DescrptDPA4C:
            continue
        from deepmd.execution.kernels.dpa4c import canonical as engine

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
        can_evaluate
        and (live or can_export_selected_graph(model))
        and is_nvidia(target)
        and bool(atomic.supports_canonical_graph())
        and model.get_dim_fparam() == 0
        and model.get_dim_aparam() == 0
        and not atomic.required_topologies()
    ):
        if atomic.has_message_passing_across_ranks() and not supports_exchange(target):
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
