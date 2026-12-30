# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select and compose a training kernel with its differentiable readout."""

from __future__ import (
    annotations,
)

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
    graph_model,
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device,
    cuda_train_level,
)
from deepmd.pt_expt.runtime.precision import (
    amp_device_error,
    hvp_method,
    resolve_amp_mode,
)

if TYPE_CHECKING:
    from types import (
        EllipsisType,
        ModuleType,
    )

    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.pt_expt.execution.compiler import (
        CompiledRegion,
    )
    from deepmd.pt_expt.kernels.train import (
        Outputs,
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
    outputs: Outputs
    request: frozenset[str] | None
    scope: CompileScope
    readout: type | None = None

    def evaluate(
        self,
        model: torch.nn.Module,
        graph: NeighborGraph,
        atype: torch.Tensor,
        *,
        charge_spin: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        topologies: dict[str, Any] | None,
        spin: torch.Tensor | None,
        compiler: CompiledRegion | None = None,
    ) -> dict[str, torch.Tensor]:
        """Apply the selected head to current parameters, statistics and geometry."""
        from deepmd.pt_expt.kernels.train import (
            Derivative,
            Head,
            Terms,
            TrainingStep,
            bind_batch,
        )

        engine, outputs = self.engine, self.outputs
        atomic = model.atomic_model
        learned, pair = self.parts
        d, fitting = learned.descriptor, learned.fitting_net
        dtype = resolve_amp_mode(d)
        if dtype is not None and (
            error := amp_device_error(dtype, graph.edge_vec.device)
        ):
            raise RuntimeError(error)
        energy = outputs.head == Head.ENERGY
        name = fitting.var_name
        references = d.ntypes if energy and fitting.needs_vacuum_descriptor() else 0
        inputs = bind_batch(learned, graph, atype, charge_spin, references)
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
            from deepmd.pt_expt.execution.long_range import (
                prepare_long_range,
            )

            long_range = prepare_long_range(
                learned,
                graph,
                inputs.types[: atype.shape[0]],
                inputs.weight.bool(),
                charge_spin,
                fparam,
                aparam,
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
            from deepmd.pt_expt.execution.property import (
                evaluate_property,
            )

            return evaluate_property(
                learned,
                values,
                graph,
                inputs.types,
                inputs.weight.bool(),
                fparam,
                aparam,
                request=self.request,
                compiler=compiler,
            )
        result = {"mask": inputs.weight.int()}
        if values is not None:
            result[name] = values
        if total is not None:
            result[f"{name}_redu"] = total
        if force is not None:
            result["energy_derv_r"] = force.to(graph.edge_vec.dtype)[:, None, :]
        if virial is not None:
            result["energy_derv_c_redu"] = virial.to(graph.edge_vec.dtype)[:, None, :]
        if force_mag is not None:
            result["energy_derv_r_mag"] = force_mag.to(spin.dtype)[:, None, :]
        return result


def resolve_training_engine(
    model: Any,
    *,
    device: torch.device,
    request: frozenset[str] | None = None,
    compute_virial: bool = True,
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
    magnetic fields and frame virial on full neighborhoods. Finite differences
    use independent force evaluations. Exact second derivatives require
    differentiable operators. Compilation planning omits the spin argument
    until a concrete batch is available.
    """
    if (
        not model.training
        or device.type != "cuda"
        or (do_atomic_virial and (request is None or "atom_virial" in request))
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
    if select is None or not desc.training or not desc.uses_graph_lower():
        return None
    kind = model_output_kind(model)
    if kind not in ("ener", "property"):
        return None
    energy = kind == "ener"
    long_range = learned.has_long_range()
    if spin is not ...:
        if (spin is not None) != learned.add_spin_ebd:
            return None
        if spin is not None and not spin.is_floating_point():
            return None
    if (
        (learned.add_spin_ebd and not energy)
        or learned.has_experts()
        or atomic.atom_exclude_types
        or atomic.pair_exclude_types
        or (energy and fitting.exclude_types)
        or (energy and not long_range and (fparam is not None or aparam is not None))
        or (
            topologies is not None
            and topologies.keys() != set(learned.required_topologies())
        )
        or (
            getattr(model, "_hessian_enabled", False)
            and (request is None or "hessian" in request)
        )
    ):
        return None
    from deepmd.pt_expt.kernels.train import (
        Derivative,
        Head,
        Outputs,
        available,
        supports_invariant_head,
        supports_weight,
    )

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
        if pair is not None or long_range:
            return None
        from deepmd.pt_expt.fitting.property_fitting import (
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
    name = fitting.var_name
    outputs = Outputs(
        head,
        request is None or f"atom_{name}" in request,
        request is None or name in request,
        Derivative.select(
            energy and (request is None or "force" in request),
            energy and compute_virial and (request is None or "virial" in request),
            learned.add_spin_ebd and (request is None or "force_mag" in request),
        ),
        requires_l1,
    )
    backward = torch.is_grad_enabled() and (
        outputs.atomic or outputs.reduced or outputs.physical
    )
    if not available(
        engine.NAMESPACE, outputs, long_range=long_range, backward=backward
    ):
        return None
    readout = None
    if long_range:
        select_readout = getattr(learned.long_range, "training_readout", None)
        if select_readout is not None:
            readout = select_readout()
        if readout is None:
            scope = CompileScope.LONG_RANGE
    return TrainingEngine(parts, engine, outputs, request, scope, readout)


def compile_scope(
    model: torch.nn.Module,
    device: torch.device,
    *,
    request: frozenset[str] | None = None,
) -> CompileScope:
    """Plan compilation before the trainer has sampled a batch."""
    model = graph_model(model)
    if model_uses_bounded_neighbors(model):
        return CompileScope.MODEL
    if hvp_method() == "finite_difference":
        # Displacements always require force pullbacks. A mask-only center
        # without spin is evaluated directly from the graph's physical rows.
        force = frozenset({"force"})
        route = resolve_training_engine(model, device=device, request=force)
        if route is None:
            return CompileScope.MODEL
        if request == {"hvp"} and not model.has_spin():
            return route.scope
    route = resolve_training_engine(model, device=device, request=request)
    return CompileScope.MODEL if route is None else route.scope
