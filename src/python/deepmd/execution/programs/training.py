# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind training programs to the geometry and physical outputs of each task."""

from __future__ import (
    annotations,
)

from enum import (
    Enum,
    auto,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    Protocol,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.atomic_model import (
    BaseAtomicModel,
)
from deepmd.dpmodel.model.base_model import (
    model_output_kind,
)
from deepmd.execution.contract import (
    ModelParts,
)
from deepmd.execution.programs.compiler import (
    has_module_hooks,
)
from deepmd.execution.runtime.target import (
    backend_device,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.dpmodel.output_def import (
        OutputRequest,
    )
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )
    from deepmd.execution.programs.graph import (
        GraphInputs,
    )


class CompileScope(Enum):
    """Part of a graph evaluation eligible for symbolic tracing."""

    MODEL = auto()
    LONG_RANGE = auto()
    PROPERTY = auto()
    NONE = auto()


class TrainingRequest(NamedTuple):
    """Static requirements of a single evaluation, including its pullback."""

    model: torch.nn.Module
    parts: ModelParts
    device: torch.device
    output_kind: str
    keys: frozenset[str] | None
    fields: OutputRequest
    compute_virial: bool
    do_atomic_virial: bool


class TrainingEngine(Protocol):
    """A descriptor's bound implementation of a whole model or a subregion."""

    @property
    def task(self) -> TrainingRequest: ...

    @property
    def scope(self) -> CompileScope: ...

    def accepts(
        self,
        inputs: GraphInputs,
        topologies: dict[str, Topology],
        *,
        probes: torch.Tensor | None,
        hessian_layout: tuple[torch.Tensor, int] | None,
    ) -> bool:
        """Check the concrete geometry and curvature layout before execution."""
        ...

    def evaluate(
        self,
        batch: GraphInputs,
        topologies: dict[str, Topology],
        *,
        probes: torch.Tensor | None,
        hessian_layout: tuple[torch.Tensor, int] | None,
        compiler: CompiledRegion | None,
    ) -> dict[str, torch.Tensor]:
        """Return model fields with parameter gradients for each requested output."""
        ...


def _second_derivatives(
    model: torch.nn.Module,
    output_kind: str,
    request: frozenset[str] | None,
    second_derivatives: bool | None,
) -> bool:
    if second_derivatives is not None:
        return second_derivatives
    if request is None:
        return bool(getattr(model, "_hessian_enabled", False))
    return output_kind == "ener" and ("hessian" in request or "hvp" in request)


def _model_has_spin(model: torch.nn.Module) -> bool:
    return model.has_spin() or model.atomic_model.supports_native_spin()


def _has_bypassed_hooks(model: torch.nn.Module, learned: torch.nn.Module) -> bool:
    """Whether any module bypassed by a descriptor training engine carries hooks."""
    readouts = set(learned.fitting_net.modules())
    if learned.long_range is not None:
        readouts.update(learned.long_range.modules())
    return any(
        has_module_hooks(module) for module in model.modules() if module not in readouts
    )


def resolve_training_engine(
    model: torch.nn.Module,
    device: torch.device,
    kind: str,
    request: frozenset[str] | None,
    fields: OutputRequest,
    do_atomic_virial: bool,
) -> TrainingEngine | None:
    """Bind the descriptor's training engine before tracing any tensor program.

    The module returned by ``descriptor.training_engine()`` supplies
    ``bind_training(task)``. An unsupported task returns None. A selected
    engine reads live parameters and may leave a readout for compilation.
    """
    if (
        not model.training
        or torch.compiler.is_compiling()
        or get_proxy_mode() is not None
    ):
        return None
    if type(model) not in getattr(model, "_implementations", {}).values():
        return None
    atomic = model.atomic_model
    if any(
        isinstance(term, BaseAtomicModel)
        and type(term) not in term._implementations.values()
        for term in model.modules()
    ):
        return None
    parts = ModelParts.resolve(atomic)
    if parts is None:
        return None
    learned = parts.learned
    if _has_bypassed_hooks(model, learned):
        return None
    select = getattr(learned.descriptor, "training_engine", None)
    if not callable(select) or not learned.descriptor.training:
        return None
    task = TrainingRequest(
        model,
        parts,
        device,
        kind,
        request,
        fields,
        compute_virial=True,
        do_atomic_virial=do_atomic_virial,
    )
    return select().bind_training(task)


class TrainingCall(NamedTuple):
    """Public outputs, resolved derivatives and kernel bound to one evaluation."""

    model: torch.nn.Module
    device: torch.device
    request: frozenset[str] | None
    fields: OutputRequest
    engine: TrainingEngine | None
    mask_only: bool
    do_atomic_virial: bool = False
    magnetic: bool = False

    @property
    def scope(self) -> CompileScope:
        if self.mask_only:
            return CompileScope.NONE
        return CompileScope.MODEL if self.engine is None else self.engine.scope


class TrainingPlan(NamedTuple):
    """Use the same displaced call for both signs of every finite difference."""

    model: torch.nn.Module
    request: frozenset[str] | None
    center: TrainingCall
    displaced: TrainingCall | None

    @property
    def scope(self) -> CompileScope:
        center = self.center.scope
        if self.displaced is None:
            return center
        other = self.displaced.scope
        # A generic forward requires the full compiler. Two fused calls
        # on one model can only need the same learned subregion.
        if center is CompileScope.MODEL or other is CompileScope.MODEL:
            return CompileScope.MODEL
        return other if center is CompileScope.NONE else center


def finite_difference_requests(
    request: frozenset[str] | None,
) -> tuple[frozenset[str] | None, frozenset[str]]:
    """Select center observables and the force at each displaced geometry."""
    center = None if request is None else request - {"hvp"}
    return center, frozenset({"force"})


def can_use_graph_mask(request: frozenset[str] | None, *, magnetic: bool) -> bool:
    """Only a nonmagnetic center can obtain all masks from the physical graph."""
    return not magnetic and request is not None and request.issubset({"mask"})


def bind_call(
    model: torch.nn.Module,
    device: torch.device,
    *,
    request: frozenset[str] | None = None,
    do_atomic_virial: bool = False,
    magnetic: bool | None = None,
    second_derivatives: bool | None = None,
) -> TrainingCall:
    """Resolve physical outputs once and bind any matching training engine."""
    kind = model_output_kind(model)
    target = backend_device(device)
    has_spin = _model_has_spin(model) if magnetic is None else magnetic
    second = _second_derivatives(model, kind, request, second_derivatives)
    fields = model.atomic_output_def().request(
        request,
        kind,
        do_atomic_virial=do_atomic_virial,
        magnetic=has_spin,
        second_derivatives=second,
    )
    mask_only = not second and can_use_graph_mask(request, magnetic=has_spin)
    engine = None
    if not mask_only:
        engine = resolve_training_engine(
            model, target, kind, request, fields, do_atomic_virial
        )
    return TrainingCall(
        model=model,
        device=target,
        request=request,
        fields=fields,
        engine=engine,
        mask_only=mask_only,
        do_atomic_virial=do_atomic_virial,
        magnetic=has_spin,
    )


@torch.enable_grad()
def bind_training(
    model: torch.nn.Module,
    device: torch.device,
    *,
    request: frozenset[str] | None = None,
    hessian_method: str | None = None,
    do_atomic_virial: bool | None = None,
    magnetic: bool | None = None,
) -> TrainingPlan:
    """Resolve the derivative requirements once for each task."""
    has_spin = _model_has_spin(model) if magnetic is None else magnetic

    def bind(
        keys: frozenset[str] | None,
        *,
        atomic_virial: bool | None = do_atomic_virial,
        second_derivatives: bool | None = None,
    ) -> TrainingCall:
        site_virial = (
            keys is not None and "atom_virial" in keys
            if atomic_virial is None
            else atomic_virial
        )
        return bind_call(
            model,
            device,
            request=keys,
            do_atomic_virial=site_virial,
            magnetic=has_spin,
            second_derivatives=second_derivatives,
        )

    if hessian_method == "finite_difference":
        center, force = finite_difference_requests(request)
        return TrainingPlan(
            model,
            request,
            bind(center, second_derivatives=False),
            bind(force, atomic_virial=False, second_derivatives=False),
        )
    second = hessian_method == "exact" if hessian_method is not None else None
    return TrainingPlan(model, request, bind(request, second_derivatives=second), None)
