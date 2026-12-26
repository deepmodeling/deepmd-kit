# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable long-range energy and first derivatives at fixed node features."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    _extend_graph_aparam,
)
from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    ALL_PAIRS,
    flatten_topologies,
    unflatten_topologies,
)
from deepmd.pt.utils.compile_compat import (
    next_safe_prime,
)
from deepmd.pt_expt.execution.compiler import (
    pme_mesh_regime,
    topology_inputs,
)
from deepmd.pt_expt.model.edge_transform_output import (
    active_topology_leaves,
    releaf_topologies,
    topology_force_virial,
)
from deepmd.pt_expt.train.compiled import (
    CompiledRegion,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.utils.neighbor_graph.topology import (
        Topology,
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
    state: dict[str, torch.Tensor],
    invariant: torch.Tensor,
    l1: torch.Tensor | None,
    nodes: _Nodes,
    topologies: dict[str, Topology],
    force: bool,
    virial: bool,
) -> _Result:
    """Differentiate once with respect to independent node and geometry leaves."""
    energy = torch.func.functional_call(
        module,
        state,
        (
            invariant.to(get_xp_precision(torch, module.charge_net.precision)),
            nodes.atype,
            nodes.live,
            nodes.n_node,
            topologies,
        ),
        {
            "fparam": nodes.fparam,
            "aparam": nodes.aparam,
            "charge_spin": nodes.charge_spin,
            "l1": l1,
        },
        # The two views of a NetworkCollection point to the same modules.
        # Each parameter slot must be bound and restored exactly once.
        tie_weights=False,
    )
    energy = torch.where(nodes.live[:, None], energy, 0.0)
    if not (force or virial):
        return _Result(energy, None, None, None, None)
    active, leaves = active_topology_leaves(
        tuple(topologies.values()), compute_virial=virial
    )
    features = (invariant,) if l1 is None else (invariant, l1)
    gradients = torch.autograd.grad(
        energy.sum(), (*features, *leaves), create_graph=True
    )
    direct, _, stress = topology_force_virial(
        active,
        gradients[len(features) :],
        nodes.n_node,
        nodes.atype.shape[0],
        compute_virial=virial,
    )
    return _Result(
        energy,
        gradients[0],
        gradients[1] if l1 is not None else None,
        direct if force else None,
        stress.reshape(-1, 9) if stress is not None else None,
    )


class LongRangeBatch:
    """Long-range inputs of the physical nodes, without the vacuum references."""

    def __init__(
        self,
        module: torch.nn.Module,
        nodes: _Nodes,
        topologies: dict[str, Topology],
        force: bool,
        virial: bool,
    ) -> None:
        self.module = module
        self.nodes = nodes
        self.topologies = topologies
        self.force = force
        self.virial = virial
        self.state = dict(module.named_parameters())
        self.active = tuple(k for k, v in self.state.items() if v.requires_grad)
        self.parameters = tuple(self.state[k] for k in self.active)
        self.state.update(module.named_buffers())

    def evaluate(
        self,
        invariant: torch.Tensor,
        l1: torch.Tensor | None,
        *parameters: torch.Tensor,
    ) -> _Result:
        """Use detached parameter leaves inside the joint model's custom VJP."""
        state = {**self.state, **dict(zip(self.active, parameters, strict=True))}
        compiler = CompiledLongRange.current()
        if compiler is None:
            return _evaluate(
                self.module,
                state,
                invariant,
                l1,
                self.nodes,
                releaf_topologies(self.topologies)
                if self.force or self.virial
                else self.topologies,
                self.force,
                self.virial,
            )
        return compiler.evaluate(self, state, invariant, l1)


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
) -> LongRangeBatch:
    """Resolve conditions on the same physical frame axis as the charge network."""
    if aparam is not None and graph.n_local is not None and aparam.ndim == 3:
        aparam = _extend_graph_aparam(
            aparam, graph.n_node, graph.n_local, atype.shape[0]
        )
    fparam, charge_spin = learned._frame_conditions(
        fparam, charge_spin, graph.n_node.shape[0], graph.edge_vec
    )
    nodes = _Nodes(atype, live, graph.n_node, charge_spin, fparam, aparam)
    ordered = {name: topologies[name] for name in learned.required_topologies()}
    return LongRangeBatch(learned.long_range, nodes, ordered, force, virial)


class CompiledLongRange(CompiledRegion):
    """Compile the energy and its physical partial derivatives for one task."""

    def evaluate(
        self,
        batch: LongRangeBatch,
        state: dict[str, torch.Tensor],
        invariant: torch.Tensor,
        l1: torch.Tensor | None,
    ) -> _Result:
        """Pass the live state and topology fields to the compiled derivative graph."""
        regime = pme_mesh_regime(batch.topologies)
        key = (
            id(batch.module),
            batch.force,
            batch.virial,
            tuple(batch.topologies),
            regime,
            tuple(state),
            batch.active,
            invariant.dtype,
            invariant.requires_grad,
            None if l1 is None else (l1.dtype, l1.shape[-1]),
            batch.topologies[ALL_PAIRS].vec.dtype,
            tuple(x is not None for x in batch.nodes),
        )
        # The trace contains the physical derivatives. Its outer VJP needs
        # only the feature and parameter leaves, never a geometry Hessian.
        geometry = topology_inputs(batch.topologies)
        return self.run(
            key,
            lambda: self._trace(batch, state, invariant, l1, mesh_regime=regime),
            invariant,
            l1,
            *batch.nodes,
            *geometry,
            *state.values(),
        )

    def _trace(
        self,
        batch: LongRangeBatch,
        state: dict[str, torch.Tensor],
        invariant: torch.Tensor,
        l1: torch.Tensor | None,
        *,
        mesh_regime: str | None = None,
    ) -> torch.nn.Module:
        from deepmd.pt_expt.utils.serialization import (
            build_synthetic_topologies,
            check_mesh_compile_torch_version,
        )

        device = invariant.device
        check_mesh_compile_torch_version(self.model, device)
        # Independent node, frame, pair and reciprocal dimensions prevent FX
        # from equating two axes that coincide only in the first batch.
        forbidden = {d for v in state.values() for d in v.shape}
        forbidden.update(
            x.shape[-1] for x in batch.nodes if x is not None and x.ndim > 1
        )
        forbidden.update(invariant.shape[1:])
        if l1 is not None:
            forbidden.update(l1.shape[1:])
        nf = next_safe_prime(5, forbidden)
        n = next_safe_prime(nf + 1, forbidden)
        pairs = next_safe_prime(n + 2, forbidden)
        sample = build_synthetic_topologies(
            self.model,
            n,
            pairs,
            dtype=batch.topologies[ALL_PAIRS].vec.dtype,
            device=device,
            nframes=nf,
            forbidden=forbidden,
            mesh_regime=mesh_regime,
        )
        topology_names = tuple(sample)
        force, virial = batch.force, batch.virial
        fields = flatten_topologies(
            releaf_topologies(sample) if force or virial else sample
        )
        width = len(fields)
        names = tuple(state)
        module = batch.module

        def fn(
            scalars: torch.Tensor,
            vectors: torch.Tensor | None,
            *values: torch.Tensor | None,
        ) -> _Result:
            nodes = _Nodes(*values[: len(_Nodes._fields)])
            extra = values[len(nodes) :]
            topologies = unflatten_topologies(topology_names, extra[:width])
            tensors = dict(zip(names, extra[width:], strict=True))
            return _evaluate(
                module, tensors, scalars, vectors, nodes, topologies, force, virial
            )

        def feature(x: torch.Tensor) -> torch.Tensor:
            return x.new_empty((n, *x.shape[1:]), requires_grad=x.requires_grad)

        nodes = tuple(
            x.new_empty((size, *x.shape[1:])) if x is not None else None
            for x, size in zip(batch.nodes, (n, n, nf, nf, nf, n), strict=True)
        )
        return self.trace(
            fn,
            feature(invariant),
            feature(l1) if l1 is not None else None,
            *nodes,
            *fields,
            *state.values(),
        )
