# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the CUDA training step and its differentiable readout to a task."""

from __future__ import (
    annotations,
)

import logging
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name,
    get_deriv_name_mag,
    get_reduce_name,
)
from deepmd.execution.contract import (
    has_portable_long_range,
)
from deepmd.execution.kernels.dispatch import (
    cuda_train_level,
)
from deepmd.execution.programs.compiler import (
    has_module_hooks,
    topology_inputs,
)
from deepmd.execution.programs.gpu.nv.step import (
    CudaModelFunction,
    Derivative,
    Head,
    Outputs,
    Terms,
    bind_batch,
    missing_operators,
    supports_invariant_head,
    supports_weight,
)
from deepmd.execution.programs.training import (
    CompileScope,
    TrainingRequest,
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
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )
    from deepmd.execution.programs.graph import (
        GraphInputs,
    )


log = logging.getLogger(__name__)


class CUDATrainingEngine(NamedTuple):
    """Live components, selected CUDA output and independently compiled region."""

    task: TrainingRequest
    engine: ModuleType
    outputs: Outputs
    scope: CompileScope
    topology_names: frozenset[str]
    references: int
    readout: type | None = None

    def accepts(
        self,
        inputs: GraphInputs,
        topologies: dict[str, Topology],
        *,
        probes: torch.Tensor | None,
        hessian_layout: tuple[torch.Tensor, int] | None,
    ) -> bool:
        """Check that the batch uses complete neighborhoods and first derivatives."""
        learned = self.task.parts.learned
        spin = inputs.spin
        if (
            probes is not None
            or hessian_layout is not None
            or inputs.atype.numel() == 0
            or inputs.graph.selection is not None
            or inputs.graph.coord is not None
            or (spin is not None) != learned.add_spin_ebd
            or (spin is not None and not spin.is_floating_point())
            or not learned.descriptor.training
        ):
            return False
        if torch.is_grad_enabled():
            if (
                inputs.graph.edge_vec.requires_grad
                or (spin is not None and spin.requires_grad)
                or (inputs.charge_spin is not None and inputs.charge_spin.requires_grad)
            ):
                return False
            if learned.has_long_range():
                detach = bool(self.outputs.derivatives & Derivative.SPATIAL)
                if (
                    (inputs.fparam is not None and inputs.fparam.requires_grad)
                    or (inputs.aparam is not None and inputs.aparam.requires_grad)
                    or any(
                        t.requires_grad
                        for t in topology_inputs(topologies, detach_leaves=detach)
                    )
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
        probes: torch.Tensor | None,
        hessian_layout: tuple[torch.Tensor, int] | None,
        compiler: CompiledRegion | None,
    ) -> dict[str, torch.Tensor]:
        """Apply the selected head to current parameters, statistics and geometry."""
        graph, atype, spin = batch.graph, batch.atype, batch.spin
        engine, outputs = self.engine, self.outputs
        atomic = self.task.model.atomic_model
        learned, pair = self.task.parts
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
                None
                if learned is atomic
                else atomic.fused_parent_bias(learned).double().contiguous(),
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
        values, total, force, virial, force_mag = CudaModelFunction.apply(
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
                request=self.task.keys,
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


def bind_training(
    engine: ModuleType, task: TrainingRequest
) -> CUDATrainingEngine | None:
    """Select the CUDA head and parameter pullback provided by a kernel module."""
    target, fields = task.device, task.fields
    if (
        not is_nvidia(target)
        or cuda_train_level() != 2
        or fields.second
        or fields.atom_virial
        or hvp_method() == "exact"
        or task.output_kind not in ("ener", "property")
        or model_uses_bounded_neighbors(task.model)
    ):
        return None
    learned, pair = task.parts
    atomic = task.model.atomic_model
    desc, fitting = learned.descriptor, learned.fitting_net
    energy = task.output_kind == "ener"
    long_range = learned.has_long_range()
    if (
        not desc.uses_full_neighbors()
        or (learned.add_spin_ebd and not energy)
        or learned.has_experts()
        or atomic.atom_exclude_types
        or atomic.pair_exclude_types
        or (energy and fitting.exclude_types)
    ):
        return None
    if not supports_weight(next(desc.parameters(), None), target):
        return None
    if pair is not None and not supports_weight(pair.pair_table, target):
        return None
    requires_l1 = learned.requires_l1()
    if task.parts.feature_error(
        vectors=getattr(engine, "SUPPORTS_L1", False) and desc.get_l1_channels() > 0,
        charge_input=True,
    ):
        return None
    if not engine.supports_descriptor(desc):
        return None
    scope = CompileScope.NONE
    if energy:
        if (
            type(fitting) not in learned.base_fitting_cls._implementations.values()
            or not engine.supports_energy(fitting)
        ):
            return None
        head = Head.ENERGY
    else:
        if pair is not None or long_range or fitting.needs_vacuum_descriptor():
            return None
        from deepmd.execution.heads import (
            PropertyFittingNet,
        )

        if (
            type(fitting) is PropertyFittingNet
            and not fitting.vacuum_ref
            and supports_invariant_head(fitting)
        ):
            head = Head.PROPERTY
        else:
            head = Head.DESCRIPTOR
            scope = CompileScope.PROPERTY
    if head != Head.DESCRIPTOR:
        if len(atomic.fitting_output_def()) != 1 or has_module_hooks(
            *fitting.modules()
        ):
            return None
        if not supports_weight(next(fitting.parameters(), None), target):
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
        lr = learned.long_range
        if has_portable_long_range(lr) and not has_module_hooks(*lr.modules()):
            select_readout = getattr(lr, "training_readout", None)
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
    return CUDATrainingEngine(
        task,
        engine,
        outputs,
        scope,
        frozenset(learned.required_topologies()),
        desc.ntypes if energy and fitting.needs_vacuum_descriptor() else 0,
        readout,
    )
