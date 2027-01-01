# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable long-range energy and first derivatives at fixed node features."""

from __future__ import (
    annotations,
)

import dataclasses
from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.dpmodel.atomic_model.geometry import (
    extend_graph_aparam,
)
from deepmd.dpmodel.neighbor.graph import (
    flatten_topologies,
    unflatten_topologies,
)
from deepmd.execution.geometry.topology import (
    active_topology_leaves,
    releaf_topologies,
    topology_force_virial,
)
from deepmd.execution.programs.compiler import (
    StateSlot,
    TensorProgram,
    _trace_mode,
    bind_state,
    module_slots,
    pme_mesh_regime,
    slot_values,
    topology_inputs,
)
from deepmd.execution.programs.samples import (
    build_synthetic_topologies,
    next_safe_prime,
)
from deepmd.execution.runtime.fx import (
    stop_gradient,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )


class _Result(NamedTuple):
    """Atomic energy and partial derivatives at independent feature and geometry leaves."""

    energy: torch.Tensor
    invariant: torch.Tensor | None
    l1: torch.Tensor | None
    force: torch.Tensor | None
    virial: torch.Tensor | None


class _Nodes(NamedTuple):
    atype: torch.Tensor
    live: torch.Tensor
    n_node: torch.Tensor
    charge_spin: torch.Tensor | None
    fparam: torch.Tensor | None
    aparam: torch.Tensor | None


def _evaluate(
    module: torch.nn.Module,
    slots: tuple[StateSlot, ...],
    state: tuple[torch.Tensor, ...],
    invariant: torch.Tensor,
    l1: torch.Tensor | None,
    nodes: _Nodes,
    topologies: dict[str, Topology],
    force: bool,
    virial: bool,
) -> _Result:
    """Differentiate once with respect to independent node and geometry leaves."""
    outer_grad = torch.is_grad_enabled()
    local_grad = not outer_grad and (force or virial)
    from_inference = local_grad and torch.is_inference_mode_enabled()
    with _trace_mode(grad_enabled=True) if local_grad else nullcontext():
        scalar = module.requires_invariant()
        if local_grad:
            if scalar and not invariant.requires_grad:
                if invariant.is_inference():
                    invariant = invariant.clone()
                invariant = stop_gradient(invariant).requires_grad_(True)
            if l1 is not None and not l1.requires_grad:
                if l1.is_inference():
                    l1 = l1.clone()
                l1 = stop_gradient(l1).requires_grad_(True)
            if from_inference:
                nodes = _Nodes(
                    *(
                        x.clone() if x is not None and x.is_inference() else x
                        for x in nodes
                    )
                )
                topologies = {
                    name: dataclasses.replace(
                        topology,
                        **{
                            field.name: (
                                value.clone()
                                if (
                                    value := getattr(topology, field.name)
                                ).is_inference()
                                else value
                            )
                            for field in dataclasses.fields(topology)
                        },
                    )
                    for name, topology in topologies.items()
                }
        if force or virial:
            topologies = releaf_topologies(topologies)
        with bind_state(slots, state):
            energy = module(
                invariant,
                nodes.atype,
                nodes.live,
                nodes.n_node,
                topologies,
                fparam=nodes.fparam,
                aparam=nodes.aparam,
                charge_spin=nodes.charge_spin,
                l1=l1,
            )
        energy = torch.where(nodes.live[:, None], energy, 0.0)
        if not (force or virial):
            return _Result(energy, None, None, None, None)
        active, leaves = active_topology_leaves(
            tuple(topologies.values()), compute_virial=virial
        )
        features = (invariant,) if scalar else ()
        if l1 is not None:
            features += (l1,)
        gradients = torch.autograd.grad(
            energy.sum(), (*features, *leaves), create_graph=outer_grad
        )
        direct, _, stress = topology_force_virial(
            active,
            gradients[len(features) :],
            nodes.n_node,
            nodes.atype.shape[0],
            compute_virial=virial,
        )
        result = _Result(
            energy,
            gradients[0] if scalar else None,
            gradients[len(features) - 1] if l1 is not None else None,
            direct if force else None,
            stress.reshape(-1, 9) if stress is not None else None,
        )
    if local_grad:
        return _Result(*(x.detach() if x is not None else None for x in result))
    return result


class LongRangeBatch:
    """Long-range inputs of the physical nodes, without the vacuum references."""

    def __init__(
        self,
        module: torch.nn.Module,
        nodes: _Nodes,
        topologies: dict[str, Topology],
        force: bool,
        virial: bool,
        compiler: CompiledRegion | None,
    ) -> None:
        self.compiler = compiler
        self.module = module
        self.nodes = nodes
        self.topologies = topologies
        self.force = force
        self.virial = virial
        if compiler is None:
            self.slots, param_names = module_slots(module)
        else:
            self.slots, param_names = compiler.readout_slots(module)
        self._values = slot_values(self.slots)
        param_set = set(param_names)
        active: list[str] = []
        parameters: list[torch.Tensor] = []
        seen: dict[int, int] = {}
        slot_to_active: list[int | None] = []
        for slot, value in zip(self.slots, self._values, strict=True):
            if slot.path in param_set and value.requires_grad:
                index = seen.get(id(value))
                if index is None:
                    index = len(parameters)
                    seen[id(value)] = index
                    active.append(slot.path)
                    parameters.append(value)
                slot_to_active.append(index)
            else:
                slot_to_active.append(None)
        self.active = tuple(active)
        self.parameters = tuple(parameters)
        self._slot_to_active = tuple(slot_to_active)

    def evaluate(
        self,
        invariant: torch.Tensor,
        l1: torch.Tensor | None,
        *parameters: torch.Tensor,
    ) -> _Result:
        """Use detached parameter leaves inside the joint model's custom VJP."""
        if len(parameters) != len(self.active):
            raise ValueError(
                f"Expected {len(self.active)} active long-range parameters, "
                f"got {len(parameters)}."
            )
        state = tuple(
            parameters[index] if index is not None else original
            for original, index in zip(self._values, self._slot_to_active, strict=True)
        )
        if self.compiler is None:
            return _evaluate(
                self.module,
                self.slots,
                state,
                invariant,
                l1,
                self.nodes,
                self.topologies,
                self.force,
                self.virial,
            )
        return _compiled_response(self.compiler, self, state, invariant, l1)


def prepare_long_range(
    learned: torch.nn.Module,
    graph: NeighborGraph,
    atype: torch.Tensor,
    live: torch.Tensor,
    charge_spin: torch.Tensor | None,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    topologies: dict[str, Topology],
    *,
    force: bool = True,
    virial: bool = True,
    compiler: CompiledRegion | None = None,
    readout: type | None = None,
) -> LongRangeBatch:
    """Resolve conditions on the same physical frame axis as the charge network."""
    aparam = extend_graph_aparam(aparam, graph.n_node, graph.n_local, atype.shape[0])
    fparam, charge_spin = learned.frame_conditions(
        fparam, charge_spin, graph.n_node.shape[0], graph.edge_vec
    )
    nodes = _Nodes(atype, live, graph.n_node, charge_spin, fparam, aparam)
    ordered = {name: topologies[name] for name in learned.required_topologies()}
    if readout is not None:
        return readout(learned.long_range, nodes, ordered, force, virial)
    return LongRangeBatch(learned.long_range, nodes, ordered, force, virial, compiler)


def _compiled_response(
    compiler: CompiledRegion,
    batch: LongRangeBatch,
    state: tuple[torch.Tensor, ...],
    invariant: torch.Tensor,
    l1: torch.Tensor | None,
) -> _Result:
    """Pass the live state and topology fields to the compiled derivative graph."""
    regime = pme_mesh_regime(batch.topologies)
    geometry = topology_inputs(
        batch.topologies, detach_leaves=batch.force or batch.virial
    )
    key = (
        batch.force,
        batch.virial,
        tuple(batch.topologies),
        regime,
        None if l1 is None else l1.shape[-1],
    )
    # The trace contains the physical derivatives. Its outer VJP needs
    # only the feature and parameter leaves, never a geometry Hessian.
    return compiler.run(
        key,
        lambda: _trace(batch, state, invariant, l1, mesh_regime=regime),
        invariant,
        l1,
        *batch.nodes,
        *geometry,
        *state,
    )


def _trace(
    batch: LongRangeBatch,
    state: tuple[torch.Tensor, ...],
    invariant: torch.Tensor,
    l1: torch.Tensor | None,
    *,
    mesh_regime: str | None = None,
) -> TensorProgram:
    device = invariant.device
    # Independent node, frame, pair and reciprocal dimensions prevent FX
    # from equating two axes that coincide only in the first batch.
    forbidden = {d for v in state for d in v.shape if d > 1}
    forbidden.update((9, getattr(batch.module, "pme_order", 0)))
    forbidden.update(
        d for x in batch.nodes if x is not None for d in x.shape[1:] if d > 1
    )
    forbidden.update(d for d in invariant.shape[1:] if d > 1)
    if l1 is not None:
        forbidden.update(d for d in l1.shape[1:] if d > 1)
    nf = next_safe_prime(5, forbidden)
    n = next_safe_prime(nf + 1, forbidden)
    pairs = next_safe_prime(n + 2, forbidden)
    topology_names = tuple(batch.topologies)
    if topology_names:
        first = next(iter(batch.topologies.values()))
        topo_dtype = getattr(first, first.GEOMETRY[0]).dtype
        sample = build_synthetic_topologies(
            topology_names,
            n,
            pairs,
            dtype=topo_dtype,
            device=device,
            nframes=nf,
            forbidden=forbidden,
            mesh_regime=mesh_regime,
        )
    else:
        sample = {}
    force, virial = batch.force, batch.virial
    fields = flatten_topologies(sample)
    width = len(fields)
    slots = batch.slots
    module = batch.module

    def fn(
        scalars: torch.Tensor,
        vectors: torch.Tensor | None,
        *values: torch.Tensor | None,
    ) -> _Result:
        nodes = _Nodes(*values[: len(_Nodes._fields)])
        extra = values[len(nodes) :]
        topologies = unflatten_topologies(topology_names, extra[:width])
        return _evaluate(
            module,
            slots,
            extra[width:],
            scalars,
            vectors,
            nodes,
            topologies,
            force,
            virial,
        )

    nodes = tuple(
        x.new_zeros((size, *x.shape[1:])) if x is not None else None
        for x, size in zip(batch.nodes, (n, n, nf, nf, nf, n), strict=True)
    )
    return TensorProgram(
        fn,
        (
            invariant.new_zeros((n, *invariant.shape[1:])),
            l1.new_zeros((n, *l1.shape[1:])) if l1 is not None else None,
            *nodes,
            *fields,
            *state,
        ),
        joint=True,
    )
