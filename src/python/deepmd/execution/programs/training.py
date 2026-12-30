# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select and compose a training kernel with its differentiable readout."""

from __future__ import (
    annotations,
)

import logging
from enum import (
    Enum,
    auto,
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

from deepmd.dpmodel.model.base_model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name,
    get_deriv_name_mag,
    get_reduce_name,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    cuda_train_level,
)
from deepmd.execution.kernels.train.gpu.nv.step import (
    Derivative,
    Head,
    Outputs,
    Terms,
    TrainingStep,
    bind_batch,
    missing_operators,
    supports_invariant_head,
    supports_weight,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    amp_device_error,
    hvp_method,
    resolve_amp_mode,
)

if TYPE_CHECKING:
    from types import (
        ModuleType,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )


log = logging.getLogger(__name__)


class CompileScope(Enum):
    """Part of a graph evaluation eligible for symbolic tracing."""

    MODEL = auto()
    LONG_RANGE = auto()
    PROPERTY = auto()
    NONE = auto()


class TrainingEngine(NamedTuple):
    """Live components, selected CUDA output and independently compiled region."""

    model: torch.nn.Module
    parts: tuple[Any, Any]
    engine: ModuleType
    outputs: Outputs
    request: frozenset[str] | None
    scope: CompileScope
    device: torch.device
    topology_names: frozenset[str]
    references: int
    compute_virial: bool
    readout: type | None = None

    def accepts(
        self,
        model: torch.nn.Module,
        inputs: GraphInputs,
        topologies: dict[str, Topology],
        request: frozenset[str] | None,
        do_atomic_virial: bool,
        compute_virial: bool,
    ) -> bool:
        """Check the input-dependent constraints of a bound training kernel."""
        learned, _ = self.parts
        spin = inputs.spin
        if (
            model is not self.model
            or request != self.request
            or compute_virial != self.compute_virial
            or (do_atomic_virial and (request is None or "atom_virial" in request))
            or inputs.graph.edge_vec.device != self.device
            or (spin is not None) != learned.add_spin_ebd
            or (spin is not None and not spin.is_floating_point())
            or not learned.descriptor.training
        ):
            return False
        if self.outputs.head == Head.ENERGY and not learned.has_long_range():
            return inputs.fparam is None and inputs.aparam is None and not topologies
        return topologies.keys() == self.topology_names

    def evaluate(
        self,
        batch: GraphInputs,
        topologies: dict[str, Topology],
        *,
        compiler: CompiledRegion | None = None,
    ) -> dict[str, torch.Tensor]:
        """Apply the selected head to current parameters, statistics and geometry."""
        graph, atype, spin = batch.graph, batch.atype, batch.spin
        engine, outputs = self.engine, self.outputs
        atomic = self.model.atomic_model
        learned, pair = self.parts
        d, fitting = learned.descriptor, learned.fitting_net
        dtype = resolve_amp_mode(d)
        if dtype is not None and (
            error := amp_device_error(dtype, graph.edge_vec.device)
        ):
            raise RuntimeError(error)
        energy = outputs.head == Head.ENERGY
        name = fitting.var_name
        references = self.references
        inputs = bind_batch(learned, graph, atype, batch.charge_spin, references)
        if spin is None:
            layout = engine.Layout(d, fitting, dtype, inputs, outputs)
        else:
            moments = spin.detach().reshape(atype.numel(), 3).float()
            if references:
                moments = torch.cat((moments, learned.vacuum_spin.to(moments)))
            layout = engine.Layout(d, fitting, dtype, inputs, outputs, spin=moments)
        terms = None
        if outputs.head != Head.DESCRIPTOR:
            terms = Terms(
                fitting.bias_atom_e.double().contiguous(),
                learned.out_bias[0].double().contiguous(),
                None if energy else learned.out_std[0].double().contiguous(),
                None if learned is atomic else atomic.out_bias[0].double().contiguous(),
                None if pair is None else pair.pair_table,
                energy or fitting.distinguish_types,
                not energy and fitting.intensive,
            )
        long_range = None
        if learned.has_long_range():
            from deepmd.execution.programs.long_range import (
                prepare_long_range,
            )

            long_range = prepare_long_range(
                learned,
                graph,
                inputs.types[: atype.shape[0]],
                inputs.weight.bool(),
                batch.charge_spin,
                batch.fparam,
                batch.aparam,
                topologies,
                force=bool(outputs.derivatives & Derivative.FORCE),
                virial=bool(outputs.derivatives & Derivative.VIRIAL),
                compiler=compiler,
                readout=self.readout,
            )
        values, total, force, virial, force_mag = TrainingStep.apply(
            engine.ops,
            inputs,
            terms,
            layout,
            long_range,
            *layout.weights,
            *(long_range.parameters if long_range is not None else ()),
        )
        if outputs.head == Head.DESCRIPTOR:
            from deepmd.execution.programs.property import (
                evaluate_property,
            )

            return evaluate_property(
                learned,
                values,
                graph,
                inputs.types,
                inputs.weight.bool(),
                batch.fparam,
                batch.aparam,
                request=self.request,
                compiler=compiler,
            )
        result = {"mask": inputs.weight.int()}
        if values is not None:
            result[name] = values
        if total is not None:
            result[get_reduce_name(name)] = total
        dr, dc = get_deriv_name(name)
        if force is not None:
            result[dr] = force.to(graph.edge_vec.dtype)[:, None, :]
        if virial is not None:
            result[get_reduce_name(dc)] = virial.to(graph.edge_vec.dtype)[:, None, :]
        if force_mag is not None:
            result[get_deriv_name_mag(name)] = force_mag.to(spin.dtype)[:, None, :]
        return result


def resolve_training_engine(
    model: Any,
    *,
    device: torch.device,
    request: frozenset[str] | None = None,
    compute_virial: bool = True,
    do_atomic_virial: bool = False,
) -> TrainingEngine | None:
    """Resolve the whole-model CUDA route for a task or an individual request.

    The training engine implements a parameter pullback of energy, forces,
    magnetic fields and frame virial on full neighborhoods. Finite differences
    use independent force evaluations. Exact second derivatives require
    differentiable operators. The selected engine checks the concrete
    batch at execution time.
    """
    if (
        not model.training
        or not is_nvidia(device)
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
    if not callable(select) or not desc.training or not desc.uses_graph_lower():
        return None
    kind = model_output_kind(model)
    if kind not in ("ener", "property"):
        return None
    energy = kind == "ener"
    long_range = learned.has_long_range()
    if (
        (learned.add_spin_ebd and not energy)
        or learned.has_experts()
        or atomic.atom_exclude_types
        or atomic.pair_exclude_types
        or (energy and fitting.exclude_types)
    ):
        return None
    fields = model.atomic_output_def().request(
        request,
        kind,
        do_atomic_virial=do_atomic_virial,
        compute_virial=compute_virial,
        magnetic=learned.add_spin_ebd,
        second_derivatives=energy
        and (
            getattr(model, "_hessian_enabled", False)
            if request is None
            else "hessian" in request or "hvp" in request
        ),
    )
    if fields.second or fields.atom_virial:
        return None
    target = backend_device(device)
    if not supports_weight(next(desc.parameters(), None), target):
        return None
    if pair is not None and not supports_weight(pair.pair_table, target):
        return None
    engine = select()
    requires_l1 = learned.requires_l1()
    if requires_l1 and not (
        getattr(engine, "SUPPORTS_L1", False) and desc.get_l1_channels() > 0
    ):
        return None
    if not engine.supports_descriptor(desc):
        return None
    scope = CompileScope.NONE
    if energy:
        if not engine.supports_energy(fitting):
            return None
        head = Head.ENERGY
    else:
        if pair is not None or long_range or fitting.needs_vacuum_descriptor():
            return None
        from deepmd.execution.heads import (
            PropertyFittingNet,
        )

        if (
            isinstance(fitting, PropertyFittingNet)
            and not fitting.vacuum_ref
            and supports_invariant_head(fitting)
        ):
            head = Head.PROPERTY
        else:
            head = Head.DESCRIPTOR
            scope = CompileScope.PROPERTY
    if head != Head.DESCRIPTOR and not supports_weight(
        next(fitting.parameters(), None), target
    ):
        return None
    outputs = Outputs(
        head,
        fields.atomic,
        fields.reduced,
        Derivative.select(fields.force, fields.virial, fields.magnetic),
        requires_l1,
    )
    backward = torch.is_grad_enabled() and (
        outputs.atomic or outputs.reduced or outputs.physical
    )
    missing = missing_operators(
        engine.NAMESPACE, outputs, long_range=long_range, backward=backward
    )
    if missing:
        log.debug(
            "Training request %s needs unavailable operators %s", outputs, missing
        )
        return None
    readout = None
    if long_range:
        select_readout = getattr(learned.long_range, "training_readout", None)
        if select_readout is not None:
            readout = select_readout()
        if readout is None:
            scope = CompileScope.LONG_RANGE
    log.debug(
        "Bound %s for %s on %s (compilation scope %s)",
        engine.NAMESPACE,
        outputs,
        target,
        scope.name,
    )
    return TrainingEngine(
        model,
        parts,
        engine,
        outputs,
        request,
        scope,
        target,
        frozenset(learned.required_topologies()),
        desc.ntypes if energy and fitting.needs_vacuum_descriptor() else 0,
        compute_virial,
        readout,
    )


class TrainingCall(NamedTuple):
    """Outputs and kernel bound to one geometry of a training objective."""

    request: frozenset[str] | None
    engine: TrainingEngine | None
    mask_only: bool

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


@torch.enable_grad()
def bind_training(
    model: torch.nn.Module,
    device: torch.device,
    *,
    request: frozenset[str] | None = None,
    hessian_method: str | None = None,
) -> TrainingPlan:
    """Resolve the derivative requirements once for each task."""
    can_fuse = (
        hessian_method != "exact"
        and is_nvidia(device)
        and not model_uses_bounded_neighbors(model)
    )

    def bind(keys: frozenset[str] | None) -> TrainingCall:
        mask_only = can_use_graph_mask(keys, magnetic=model.has_spin())
        engine = None
        if can_fuse and not mask_only:
            engine = resolve_training_engine(
                model,
                device=device,
                request=keys,
                do_atomic_virial=keys is not None and "atom_virial" in keys,
            )
        return TrainingCall(keys, engine, mask_only)

    if hessian_method == "finite_difference":
        center, force = finite_difference_requests(request)
        return TrainingPlan(model, request, bind(center), bind(force))
    return TrainingPlan(model, request, bind(request), None)
