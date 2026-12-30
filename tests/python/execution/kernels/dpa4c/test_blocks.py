# SPDX-License-Identifier: LGPL-3.0-or-later
"""Message-passing blocks, node tiling and exchange of halo rows."""

import dataclasses
from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    attach_edge_csr,
)
from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    _reference_backward,
    _reference_forward,
    build_compression_artifacts,
)

from .canonical import (
    _check_canonical_against_reference,
    _check_fused,
    _energy_derivatives,
    _padded_storage,
    _to_cpu,
)
from .support import (
    _CLAMP,
    _GPU,
    _arguments,
    _assert_close_at_scale,
    _build_descriptor,
    _canonical_cluster,
    _contact_zones,
    _empty_graph,
    _energy_fitting,
    _fused_arguments,
)


@pytest.mark.parametrize("node_count", [0, 2])
def test_empty_multiblock_reference_preserves_feature_width(node_count: int) -> None:
    """Zero-edge graphs retain the declared node and feature axes through backward."""
    descriptor = _build_descriptor(8, n_blocks=2, device="cpu")
    graph, atype = _empty_graph("cpu", node_count)
    expected = descriptor.call_graph(graph, atype).invariant
    artifacts = build_compression_artifacts(descriptor)
    arguments = _arguments(descriptor, graph, atype, artifacts)
    output, state = _reference_forward(
        graph.edge_vec, *arguments, blocks_record=artifacts["blocks"]
    )
    assert output.shape == (node_count, descriptor.get_dim_out())
    torch.testing.assert_close(output, expected)
    gradients = _reference_backward(
        torch.ones_like(output),
        state,
        graph.edge_vec,
        *arguments,
        graph.edge_vec.new_empty(0),
        graph.edge_vec.new_empty(0),
        blocks_record=artifacts["blocks"],
    )
    assert gradients[0].shape == (0, 3)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()


def _activate_blocks(descriptor: DescrptDPA4C) -> None:
    """Draw every zero-initialized map and the field gains of the further blocks."""
    generator = np.random.default_rng(97)
    with torch.no_grad():
        for block in descriptor.attentions:
            for module in block.modules():
                weight = getattr(module, "w", None)
                if (
                    isinstance(weight, torch.Tensor)
                    and weight.ndim == 2
                    and not weight.any()
                ):
                    weight.copy_(
                        torch.as_tensor(
                            generator.normal(size=tuple(weight.shape)),
                            dtype=weight.dtype,
                        )
                    )
            gain = block.adam_field_gain
            gain.copy_(
                torch.as_tensor(
                    generator.normal(size=tuple(gain.shape)), dtype=gain.dtype
                )
            )


def _build_block_descriptor(
    channels: int,
    lmax: int,
    radial_modes: int,
    rcut: Sequence[float],
    spin_mode: str | None = None,
    **clamp: float,
) -> DescrptDPA4C:
    """Return an fp32 descriptor of ``len(rcut)`` blocks with active further blocks.

    Block ``k`` reads the edges within ``rcut[k]``. A spin-conditioned
    descriptor is prepared as in `_build_descriptor`, and ``clamp``
    holds the contact clamp of a bridged one. The descriptor is not
    compressed.
    """
    descriptor = _build_descriptor(
        channels,
        lmax,
        radial_modes,
        rcut=list(rcut),
        n_blocks=len(rcut),
        spin_mode=spin_mode,
        **clamp,
    )
    _activate_blocks(descriptor)
    return descriptor


@_GPU
@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "rcut", "clamped"),
    [
        (8, 2, 0, (3.0, 3.0), False),
        (32, 2, 0, (3.0, 2.5), True),
        (64, 3, 4, (3.0, 2.5), False),
        (16, 4, 2, (3.0, 2.5, 2.0), True),
    ],
)
def test_further_blocks_match_the_uncompressed_model(
    channels: int,
    lmax: int,
    radial_modes: int,
    rcut: tuple[float, ...],
    clamped: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused operator of several blocks reproduces the uncompressed model.

    The energy, the forces, the virial and the per-atom virial of the
    compressed descriptor and the fused fitting are compared with those of the
    uncompressed descriptor and fitting differentiated by autograd. The record
    of every further block is packed from the trained maps, so the comparison
    covers the packing as well as the kernels; and the further blocks must
    change the energy by a hundred times the tolerance, which a descriptor of
    fresh blocks would not. A contact clamp makes every block read the
    separation of a close pair at its clamped value, since the states that the
    further blocks pass on are built from the first block; the cluster holds
    pairs in the frozen zone, in the transition zone and beyond the data edge,
    and the per-atom virial, which the model attributes to the source of every
    edge, pins the attribution of the forces of the further blocks.
    """
    clamp = _CLAMP if clamped else {}
    descriptor = _build_descriptor(
        channels, lmax, radial_modes, rcut=list(rcut), n_blocks=len(rcut), **clamp
    )
    neighbor_graph, graph, atype = _canonical_cluster(descriptor)
    if clamped:
        assert min(_contact_zones(descriptor, neighbor_graph, atype)) > 8
    fitting = _energy_fitting(descriptor)

    def uncompressed(edge_vec: torch.Tensor) -> torch.Tensor:
        node_descriptor = descriptor.call_graph(
            dataclasses.replace(neighbor_graph, edge_vec=edge_vec),
            atype,
            type_embedding=descriptor.type_embedding.call(),
        ).invariant
        return fitting.call_graph(node_descriptor, atype)[fitting.var_name]

    # Zero-initialized maps leave the first block unchanged.
    with torch.no_grad():
        first_energy = uncompressed(neighbor_graph.edge_vec).sum().double()
    _activate_blocks(descriptor)
    edge_vec = neighbor_graph.edge_vec.detach().requires_grad_(True)
    atom_energy = uncompressed(edge_vec)
    energy = atom_energy.detach().sum().double()
    derivatives = _energy_derivatives(neighbor_graph, edge_vec, atom_energy)

    descriptor._set_compression(build_compression_artifacts(descriptor))
    fused = _check_fused(descriptor, fitting, graph, atype, clamped, monkeypatch)
    energy_tolerance = 1e-5 * max(energy.abs().item(), 1.0)
    assert (energy - first_energy).abs().item() > 100 * energy_tolerance
    torch.testing.assert_close(
        fused[0].reshape(()), energy, atol=energy_tolerance, rtol=0
    )
    for value, reference in zip(fused[2:5], derivatives, strict=True):
        _assert_close_at_scale(value.float().reshape_as(reference), reference, 2e-4, 0)


@_GPU
@pytest.mark.parametrize(("channels", "lmax", "radial_modes"), [(32, 2, 0), (64, 3, 4)])
def test_block_scan_layout_preserves_every_output(
    channels: int, lmax: int, radial_modes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Padding and node tiles must preserve the summation order in each panel.

    Extra guard slots change the grid size without adding rows. Tiles start
    at a multiple of four rows so both two- and four-row panels remain intact.
    """
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )

    descriptor = _build_block_descriptor(channels, lmax, radial_modes, (3.0, 2.5))
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)
    _, graph, atype = _canonical_cluster(
        descriptor, node_count=1000, side=5.0 * (1000 / 40) ** (1.0 / 3.0)
    )

    def run(edges: Any) -> tuple[torch.Tensor, ...]:
        return dpa4c_canonical_compress_energy_force(
            descriptor, fitting, edges, atype, fitting.bias_atom_e[:, 0]
        )

    monkeypatch.setenv("DP_NODE_TILE", "0")
    reference = run(graph)
    padded = run(_padded_storage(graph, 9 * graph.source.shape[0]))
    for index, (actual, expected) in enumerate(zip(padded, reference, strict=True)):
        assert torch.equal(actual, expected), ("guard slots", index)
    for tile in (16, 256, 600):
        monkeypatch.setenv("DP_NODE_TILE", str(tile))
        for index, (actual, expected) in enumerate(
            zip(run(graph), reference, strict=True)
        ):
            assert torch.equal(actual, expected), (tile, index)


@_GPU
@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "rcut", "spin_mode", "clamped"),
    [
        (16, 3, 4, (3.0, 2.5), None, False),
        (64, 2, 0, (3.0, 3.0), None, False),
        (64, 3, 4, (3.0, 2.5), None, True),
        (32, 2, 0, (3.0, 2.6), "orbit", True),
        (64, 3, 4, (3.0, 2.5), "exchange", True),
        (16, 4, 2, (3.0, 2.5, 2.0), "exchange", False),
        (128, 3, 4, (3.0, 2.6, 2.2), "orbit", False),
    ],
)
def test_further_blocks_match_the_reference(
    channels: int,
    lmax: int,
    radial_modes: int,
    rcut: tuple[float, ...],
    spin_mode: str | None,
    clamped: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CUDA scans of the further blocks follow the CPU reference.

    The profiles cover every panel geometry of the further-block scans and a
    descriptor of three blocks with decreasing cutoffs; a spin-conditioned
    descriptor carries the magnetic force of its first block through the
    further ones. A contact clamp makes every block read the clamped
    separation of a close pair, with and without the analytical pair
    potential.
    """
    descriptor = _build_block_descriptor(
        channels, lmax, radial_modes, rcut, spin_mode, **(_CLAMP if clamped else {})
    )
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _check_canonical_against_reference(
        descriptor,
        clamped,
        monkeypatch,
        types=(0, 1),
    )


def _fold_halo(
    outputs: Sequence[torch.Tensor], owner: torch.Tensor, owned: int
) -> tuple[torch.Tensor, ...]:
    """Fold the forces and per-atom virials of halo rows onto their owners."""
    energy, atom_energy, force, virial, atom_virial, force_mag, mask = outputs
    index = owner.to(force.device)
    folded_force = force.new_zeros(owned, 3).index_add_(0, index, force)
    folded_virial = atom_virial.new_zeros(owned, 3, 3).index_add_(0, index, atom_virial)
    folded_mag = force_mag
    if force_mag.numel():
        folded_mag = force_mag.new_zeros(owned, 3).index_add_(0, index, force_mag)
    return (
        energy,
        atom_energy[:owned],
        folded_force,
        virial,
        folded_virial,
        folded_mag,
        mask[:owned],
    )


def _assert_outputs_close(
    actual: Sequence[torch.Tensor], expected: Sequence[torch.Tensor]
) -> None:
    """Compare operator outputs at the tolerance of the canonical parity tests."""
    for value, reference in zip(actual, expected, strict=True):
        reference = reference.cpu()
        _assert_close_at_scale(value.cpu().to(reference.dtype), reference, 2e-5, 2e-5)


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


def _border_images(
    points: np.ndarray, side: float, cut: float
) -> tuple[np.ndarray, np.ndarray, list[list[int]], list[int]]:
    """Emulate the border swaps of one process of a LAMMPS brick decomposition.

    Every dimension takes two swaps, as in LAMMPS: the atoms within ``cut`` of
    the lower face travel as images beyond the upper face, then those within
    ``cut`` of the upper face as images below the lower face. Both swaps of a
    dimension choose among the atoms present before its first swap, owned or
    received in an earlier dimension. Returns the coordinates of every atom,
    owned first, the owner of every atom, the swap table and the send list.
    """
    images = list(points)
    owner = list(range(len(points)))
    swaps = []
    send = []
    for dimension in range(3):
        present = len(images)
        for shift in (side, -side):
            chosen = [
                i
                for i in range(present)
                if (
                    images[i][dimension] < cut
                    if shift > 0
                    else images[i][dimension] >= side - cut
                )
            ]
            first = len(images)
            for i in chosen:
                image = images[i].copy()
                image[dimension] += shift
                images.append(image)
                owner.append(owner[i])
            swaps.append([0, 0, len(chosen), len(chosen), first])
            send.extend(chosen)
    return np.array(images), np.array(owner), swaps, send


@_GPU
@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "rcut", "spin_mode", "clamped", "swaps"),
    [
        (32, 2, 0, (3.0, 3.0), None, False, "self"),
        (64, 3, 4, (3.0, 2.5), None, True, "lammps"),
        (32, 2, 0, (3.0, 2.6), "orbit", True, "lammps"),
        (64, 3, 4, (3.0, 2.5), None, True, "lammps-crossing"),
        (32, 2, 0, (3.0, 2.6), "orbit", True, "lammps-crossing"),
    ],
)
def test_halo_rows_match_the_folded_frame(
    channels: int,
    lmax: int,
    radial_modes: int,
    rcut: tuple[float, ...],
    spin_mode: str | None,
    swaps: str,
    clamped: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node set with halo rows and its border plan matches the folded frame.

    The owned atoms of a periodic frame keep complete rows, and every periodic
    image within reach becomes a halo row without edges, which the border plan
    refreshes from its owner before every further block: by one self swap of
    all images, or by the six swaps of one process of a LAMMPS brick
    decomposition, whose later swaps forward images received by earlier ones.
    The forces of the halo rows, folded onto their owners, and every other
    output match those of the folded frame, in which every edge leads from the
    owner itself, on the device and in the CPU reference. Under a contact
    clamp every edge reads the clamped separation of its pair, including the
    edges between an owner and an image across a face of the frame.

    A plan that names a communicator crosses processes, and the operator then
    scans the rows whose edges read no halo row while it exchanges the halo
    rows, and the other rows after the exchange. An operator library without
    MPI copies the rows of the self swaps of such a plan on the device, which
    the crossing case takes; the CPU reference serves single-process plans
    alone.
    """
    from deepmd.execution.neighbor.canonical_graph import (
        BorderPlan,
    )

    crossing = swaps == "lammps-crossing"
    if crossing and bool(torch.ops.deepmd.enable_mpi()):
        pytest.skip("an operator library with MPI reads the communicator")
    owned, side = 48, 7.0
    descriptor = _build_block_descriptor(
        channels, lmax, radial_modes, rcut, spin_mode, **(_CLAMP if clamped else {})
    )
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)
    generator = torch.Generator(device="cuda").manual_seed(41)
    local = side * torch.rand(
        owned, 3, dtype=torch.float64, device="cuda", generator=generator
    )
    local_type = torch.arange(owned, device="cuda") % 2
    cut = max(rcut)
    if swaps == "self":
        shifts = torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0])] * 3)
        shifts = side * shifts[shifts.abs().sum(-1) > 0].to(local)
        images = (local[None] + shifts[:, None]).reshape(-1, 3)
        near = (
            torch.cdist(images, local, compute_mode="donot_use_mm_for_euclid_dist")
            .amin(-1)
            .lt(cut)
        )
        points = torch.cat((local, images[near]))
        local_index = torch.arange(owned, device="cuda")
        owner = torch.cat((local_index, local_index.repeat(shifts.shape[0])[near]))
        halo = points.shape[0] - owned
        plan = BorderPlan(
            send_nodes=owner[owned:].to(torch.int32).contiguous(),
            swaps=torch.tensor([[0, 0, halo, halo, owned]], dtype=torch.int32),
            communicator=torch.zeros(1, dtype=torch.int64),
        )
    else:
        images, owner_array, table, send = _border_images(
            local.cpu().numpy(), side, cut + 0.5
        )
        points = torch.as_tensor(images, device="cuda")
        owner = torch.as_tensor(owner_array, device="cuda")
        # A placeholder address names a communicator, which an operator
        # library without MPI never reads.
        plan = BorderPlan(
            send_nodes=torch.tensor(send, dtype=torch.int32, device="cuda"),
            swaps=torch.tensor(table, dtype=torch.int32),
            communicator=torch.full((1,), int(crossing), dtype=torch.int64),
        )
    assert points.shape[0] > owned
    moment = halo_moment = None
    if spin_mode is not None:
        moment = torch.randn(owned, 3, device="cuda", generator=generator)
        halo_moment = moment[owner]
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    reference = operator(
        *_fused_arguments(
            monkeypatch,
            descriptor,
            fitting,
            _frame_graph(points, owned, cut, owner),
            local_type,
            fitting.bias_atom_e[:, 0],
            moment,
        )
    )
    arguments = _fused_arguments(
        monkeypatch,
        descriptor,
        fitting,
        _frame_graph(points, owned, cut),
        local_type[owner],
        fitting.bias_atom_e[:, 0],
        halo_moment,
        border=plan,
    )
    _assert_outputs_close(_fold_halo(operator(*arguments), owner, owned), reference)
    if not crossing:
        _assert_outputs_close(
            _fold_halo(operator(*_to_cpu(arguments)), owner, owned),
            reference,
        )
