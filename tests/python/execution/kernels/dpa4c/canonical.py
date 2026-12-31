# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference comparisons for fused canonical energy, forces and virials."""

import dataclasses
from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    attach_edge_csr,
)
from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.geometry.communication import (
    BorderPlan,
)

from .support import (
    _assert_close_at_scale,
    _canonical_cluster,
    _energy_fitting,
    _fused_arguments,
    _moments,
)


def _padded_storage(graph: Any, slots: int) -> Any:
    """Return ``graph`` with ``slots`` guard slots past its edge storage.

    The guard slots hold zero bond vectors and the identity entries of the
    source order, and belong to no row of either CSR, as the guard slots of a
    storage that a candidate count sizes do.
    """
    storage = graph.source.shape[0]
    order = torch.arange(
        storage, storage + slots, dtype=torch.int64, device=graph.source.device
    )
    return dataclasses.replace(
        graph,
        source=torch.cat([graph.source, graph.source.new_zeros(slots)]),
        edge_vec=torch.cat([graph.edge_vec, graph.edge_vec.new_zeros(slots, 3)]),
        source_order=torch.cat(
            [graph.source_order, order.to(graph.source_order.dtype)]
        ),
    )


def _to_cpu(value: Any) -> Any:
    """Return a tensor, or a list of tensors, on the CPU, and anything else unchanged."""
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value


def _check_canonical_against_reference(
    descriptor: DescrptDPA4C,
    bridged: bool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    node_count: int = 40,
    side: float = 5.0,
    halo: int = 0,
    placeholders: bool = False,
    frames: int = 1,
    types: Sequence[int] | None = None,
    compare_direct: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compare the fused CUDA operator with its CPU reference.

    The graph holds ``frames`` frames, the last ``halo`` nodes of each left
    unowned, and ``placeholders`` replaces the source CSR by the two-entry
    placeholders of a caller that declines the per-atom virial. The atoms of a
    system of several types cycle through ``types``. A bridged descriptor takes
    the pair potential of its own type map, and is compared without it as
    well: the tolerance follows the largest magnitude of every output, and the
    pair potential of the short bonds of the random cluster dominates the
    forces. A spin-conditioned descriptor receives random moments, and its
    single-type system consists of type 0, which carries the spin branch.
    When ``compare_direct`` is set, both low-rank and direct CUDA scans
    must match the same CPU reference, which reads only the direct table.
    Return the learned outputs without the analytical pair potential.
    """
    if types is None:
        types = (1,) if descriptor.spin is None else (0,)
    _, graph, atype = _canonical_cluster(
        descriptor, node_count, side, frames=frames, types=types, halo=halo
    )
    if placeholders:
        graph = graph.without_source_csr()
    return _check_fused(
        descriptor,
        _energy_fitting(descriptor),
        graph,
        atype,
        bridged,
        monkeypatch,
        compare_direct=compare_direct,
    )


def _check_radial_response(
    descriptor: DescrptDPA4C,
    arguments: list[Any],
    direct: list[Any],
    baselines: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Scale the same scalar-only channels through each scan's own operand."""
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    names = [arg.name for arg in operator.default._schema.arguments]
    basis = names.index("basis_matrix")
    radial = names.index("table")
    low_rank = arguments.copy()
    low_rank[basis] = 0.5 * arguments[basis]
    # Each row stores four leading coefficients per channel, then two trailing.
    width = descriptor.channels + descriptor.radial_modes
    first = descriptor.channels - low_rank[basis].shape[1]
    changed = direct.copy()
    table = direct[radial].clone()
    table[:, 4 * first : 4 * descriptor.channels] *= 0.5
    table[:, 4 * width + 2 * first : 4 * width + 2 * descriptor.channels] *= 0.5
    changed[radial] = table
    # With five to eight types and no radial modes, the forward scan reads
    # the basis while the force scan reads the direct table. Perturbing one
    # operand tests the forward path alone.
    expected = operator(*_to_cpu(changed))[1]
    for inputs, baseline in zip((low_rank, changed), baselines, strict=True):
        atom_energy = operator(*inputs)[1]
        _assert_close_at_scale(atom_energy.cpu(), expected, atol=2e-5, rtol=2e-5)
        assert not torch.allclose(atom_energy, baseline)


def _check_fused(
    descriptor: DescrptDPA4C,
    fitting: Any,
    graph: Any,
    atype: torch.Tensor,
    bridged: bool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    compare_direct: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compare the same operator inputs on both devices and return the learned term."""
    from deepmd.dpmodel.atomic_model.inner_potential import (
        InnerPotential,
    )

    spin = None
    if descriptor.spin is not None:
        spin = _moments(len(atype), atype.device, seed=13)
    pair_table = (
        torch.as_tensor(
            InnerPotential(descriptor.get_type_map(), precision="float32").pair_table,
            device="cuda",
        )
        if bridged
        else None
    )
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    for table in (pair_table, None) if bridged else (None,):
        arguments = _fused_arguments(
            monkeypatch,
            descriptor,
            fitting,
            graph,
            atype,
            fitting.bias_atom_e[:, 0],
            spin,
            table,
        )
        reference = operator(*_to_cpu(arguments))
        kernel = operator(*arguments)
        assert kernel[4].is_contiguous()
        variants = [kernel]
        if compare_direct:
            dense = arguments.copy()
            names = [arg.name for arg in operator.default._schema.arguments]
            for name in ("basis_table", "basis_matrix"):
                slot = names.index(name)
                assert arguments[slot].numel()
                dense[slot] = arguments[slot].new_empty(0)
            direct = operator(*dense)
            variants.append(direct)
            if table is None:
                _check_radial_response(
                    descriptor, arguments, dense, (kernel[1], direct[1])
                )
        for variant in variants:
            for actual, expected in zip(variant, reference, strict=True):
                _assert_close_at_scale(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
    return kernel


def _energy_derivatives(
    graph: Any, edge_vec: torch.Tensor, atom_energy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble autograd forces and both virials from the unfused fitting."""
    from deepmd.execution.kernels.graph.edge_force_virial import (
        edge_force_virial,
    )

    (edge_gradient,) = torch.autograd.grad(atom_energy.sum(), edge_vec)
    force, atom_virial, virial, _ = edge_force_virial(
        edge_gradient,
        edge_vec.detach(),
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        graph.n_node,
        edge_vec.new_empty(0),
        atom_energy.shape[0],
        True,
    )
    return force, virial, atom_virial


def _frame_graph(
    points: torch.Tensor,
    owned: int,
    rcut: float,
    owner: torch.Tensor | None = None,
) -> Any:
    """Return the compact canonical graph of the rows of the first ``owned`` atoms.

    Every atom within ``rcut`` of an owned atom is the source of one of its
    edges. The node set holds every atom, the rows of the others without
    edges, or, given the ``owner`` of every atom, the owned atoms alone, every
    edge then leading from the owner of its source.
    """
    from deepmd.execution.neighbor.canonical_graph import (
        canonical_graph_from_neighbor_graph,
    )

    distance = torch.cdist(
        points[:owned], points, compute_mode="donot_use_mm_for_euclid_dist"
    )
    destination, source = torch.nonzero(
        (distance < rcut) & (distance > 1e-8), as_tuple=True
    )
    edge_vec = (points[source] - points[destination]).to(torch.float32)
    node_count = points.shape[0]
    if owner is not None:
        source = owner[source]
        node_count = owned
    graph = NeighborGraph(
        n_node=torch.tensor([node_count], device=points.device),
        edge_index=torch.stack((source, destination)),
        edge_vec=edge_vec,
        edge_mask=torch.ones(source.shape[0], dtype=torch.bool, device=points.device),
        n_local=torch.tensor([owned], device=points.device),
    )
    return canonical_graph_from_neighbor_graph(
        attach_edge_csr(graph, node_count, canonicalize=True)
    )


def _self_images(
    local: torch.Tensor, side: float, cut: float
) -> tuple[torch.Tensor, torch.Tensor, BorderPlan]:
    """Collect nearby periodic images and their owners for a single self exchange."""
    owned = local.shape[0]
    shifts = torch.cartesian_prod(*[local.new_tensor([-1.0, 0.0, 1.0])] * 3)
    shifts = side * shifts[shifts.abs().sum(-1) > 0]
    images = (local[None] + shifts[:, None]).reshape(-1, 3)
    near = (
        torch.cdist(images, local, compute_mode="donot_use_mm_for_euclid_dist")
        .amin(-1)
        .lt(cut)
    )
    points = torch.cat((local, images[near]))
    local_index = torch.arange(owned, device=local.device)
    owner = torch.cat((local_index, local_index.repeat(shifts.shape[0])[near]))
    halo = points.shape[0] - owned
    plan = BorderPlan(
        send_nodes=owner[owned:].to(torch.int32).contiguous(),
        swaps=torch.tensor([[0, 0, halo, halo, owned]], dtype=torch.int32),
        communicator=torch.zeros(1, dtype=torch.int64),
    )
    return points, owner, plan
