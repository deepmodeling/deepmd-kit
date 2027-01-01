# SPDX-License-Identifier: LGPL-3.0-or-later
"""Message-passing blocks, node tiling and exchange of halo rows."""

import dataclasses
from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    build_compression_artifacts,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.reference import (
    from_graph,
)
from deepmd.execution.kernels.dpa4c.selection import (
    bind_descriptor,
)
from tests.cases.model_inputs.dpa4c import (
    activate_blocks,
)
from tests.python.execution.graph_inputs.periodic import (
    compact_graph,
    periodic_images,
    with_guards,
)
from tests.python.execution.kernels.dpa4c.fixtures.compact_reference import (
    _check_canonical_against_reference,
    _check_fused,
    _energy_derivatives,
    _to_cpu,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (  # noqa: F401
    _canonical_cluster,
    _empty_graph,
    release_graph_template,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _CPU,
    _GPU,
    _assert_close_at_scale,
    _contact_zones,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _CLAMP,
    _arguments,
    _build_descriptor,
    _energy_fitting,
    _fused_arguments,
)
from tests.support.pytest.numerics import (
    ordered_reductions,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.cpu_ci
@pytest.mark.parametrize("node_count", [0, 2])
def test_empty_multiblock_reference_preserves_feature_width(node_count: int) -> None:
    """Zero-edge graphs retain the declared node and feature axes through backward."""
    descriptor = _build_descriptor(8, n_blocks=2, device="cpu")
    graph, atype = _empty_graph("cpu", node_count)
    expected = bind_descriptor(descriptor)(descriptor, graph, atype).invariant
    artifacts = build_compression_artifacts(descriptor)
    arguments = _arguments(descriptor, graph, atype, artifacts)
    inputs = from_graph(graph.edge_vec, *arguments, blocks_record=artifacts["blocks"])
    output, _ = inputs.forward()
    assert output.shape == (node_count, descriptor.get_dim_out())
    torch.testing.assert_close(output, expected)
    gradients = inputs.cotangents(torch.ones_like(output))
    assert gradients[0].shape == (0, 3)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()


@pytest.mark.native_cpu_ci
@_CPU
def test_inference_mode_preserves_the_halo_pullback() -> None:
    """The plan of each self swap may be built inside inference mode."""
    from deepmd.execution.kernels.dpa4c.readout import (
        dpa4c_canonical_compress_energy_force,
    )

    descriptor = _build_descriptor(8, n_blocks=2, device="cpu")
    activate_blocks(descriptor, seed=97)
    descriptor.enable_compression(0.5)
    fitting = _energy_fitting(descriptor)

    def evaluate() -> tuple[torch.Tensor, ...]:
        points = torch.tensor([[0.0, 0.1, 0.1], [4.0, 0.2, 0.2]])
        images, owner, plan = periodic_images(points, 5.0, 3.0)
        assert plan.send_nodes.numel() == 2
        return dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            compact_graph(images, 2, 3.0),
            owner,
            fitting.bias_atom_e[:, 0],
            border=plan,
        )

    expected = evaluate()
    with torch.inference_mode():
        torch.testing.assert_close(evaluate(), expected)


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
    activate_blocks(descriptor, seed=97)
    return descriptor


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "rcut", "clamped"),
    [
        (8, 2, 0, (3.0, 3.0), False),
        (32, 2, 0, (3.0, 2.5), True),
        (64, 3, 8, (3.0, 2.5), False),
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
    """Compare energy, forces and virials with the uncompressed model.

    Activating later blocks makes their omission observable. Per-atom virials
    locate each contribution on its source atom. Clamped separations enter
    the first block and propagate to every later block, so the sample spans
    frozen, transition and unmodified contacts.
    """
    clamp = _CLAMP if clamped else {}
    descriptor = _build_descriptor(
        channels, lmax, radial_modes, rcut=list(rcut), n_blocks=len(rcut), **clamp
    )
    if channels == 8:
        # The cube's diameter is below both cutoffs. Every other atom
        # belongs to the row, including the 49th neighbor.
        neighbor_graph, graph, atype = _canonical_cluster(descriptor, 50, 1.5)
        assert torch.all(graph.destination_row_ptr.diff() == 49)
        assert torch.all(graph.source_row_ptr.diff() == 49)
    else:
        neighbor_graph, graph, atype = _canonical_cluster(descriptor)
    if clamped:
        assert min(_contact_zones(descriptor, neighbor_graph, atype)) > 8
    fitting = _energy_fitting(descriptor)

    def uncompressed(edge_vec: torch.Tensor) -> torch.Tensor:
        node_descriptor = bind_descriptor(descriptor)(
            descriptor,
            dataclasses.replace(neighbor_graph, edge_vec=edge_vec),
            atype,
            type_embedding=descriptor.type_embedding.call(),
        ).invariant
        return fitting.call_graph(node_descriptor, atype)[fitting.var_name]

    # Unordered FP32 moment sums in dense rows can vary by more than the
    # interpolation tolerance. Fix only the uncompressed reference order.
    with ordered_reductions():
        # Zero-initialized maps leave the first block unchanged.
        with torch.no_grad():
            first_energy = uncompressed(neighbor_graph.edge_vec).sum().double()
        activate_blocks(descriptor, seed=97)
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


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(("channels", "lmax", "radial_modes"), [(32, 2, 0), (64, 3, 4)])
def test_block_scan_layout_preserves_every_output(
    channels: int, lmax: int, radial_modes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Padding and node tiles must preserve the summation order in each panel.

    Extra guard slots change the grid size without adding rows. Tiles start
    at a multiple of four rows so both two- and four-row panels remain intact.
    """
    from deepmd.execution.kernels.dpa4c.readout import (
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
    padded = run(with_guards(graph, 9 * graph.source.shape[0]))
    for index, (actual, expected) in enumerate(zip(padded, reference, strict=True)):
        assert torch.equal(actual, expected), ("guard slots", index)
    for tile in (16, 256, 600):
        monkeypatch.setenv("DP_NODE_TILE", str(tile))
        for index, (actual, expected) in enumerate(
            zip(run(graph), reference, strict=True)
        ):
            assert torch.equal(actual, expected), (tile, index)
    # A partial panel can change the order of summation.
    monkeypatch.setenv("DP_NODE_TILE", "17")
    _assert_outputs_close(run(graph), reference)


@pytest.mark.cuda_ci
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
    assert not mask[owned:].any()
    assert not atom_energy[owned:].any()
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


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "rcut", "spin_mode", "clamped", "swaps"),
    [
        (32, 2, 0, (3.0, 3.0), None, False, "self"),
        (64, 3, 4, (3.0, 2.5), None, True, "lammps"),
        (32, 2, 0, (3.0, 2.6), "orbit", True, "lammps"),
        (64, 3, 4, (3.0, 2.5), None, True, "lammps-prepared"),
        (32, 2, 0, (3.0, 2.6), "orbit", True, "lammps-prepared"),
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
    """Folding image forces and virials onto their owners recovers the periodic frame."""
    prepared = swaps == "lammps-prepared"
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
    # LAMMPS exchanges candidates out to the cutoff plus its 0.5 Å skin.
    points, owner, plan = periodic_images(
        local,
        side,
        cut if swaps == "self" else cut + 0.5,
        swaps.removesuffix("-prepared"),
    )
    assert points.shape[0] > owned
    graph = compact_graph(points, owned, cut)
    if prepared:
        # Retain only the halo rows used as sources and their forwarding paths.
        required = torch.zeros(points.shape[0], dtype=torch.int32, device="cuda")
        required[graph.source.to(torch.long)] = 1
        table = torch.ops.deepmd.prepare_border_exchange(
            plan.send_nodes,
            plan.swaps,
            plan.communicator,
            points.shape[0],
            required,
        )
        plan = dataclasses.replace(plan, swaps=table)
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
            compact_graph(points, owned, cut, owner),
            local_type,
            fitting.bias_atom_e[:, 0],
            moment,
        )
    )
    arguments = _fused_arguments(
        monkeypatch,
        descriptor,
        fitting,
        graph,
        local_type[owner],
        fitting.bias_atom_e[:, 0],
        halo_moment,
        border=plan,
    )
    _assert_outputs_close(_fold_halo(operator(*arguments), owner, owned), reference)
    if not prepared:
        _assert_outputs_close(
            _fold_halo(operator(*_to_cpu(arguments)), owner, owned),
            reference,
        )
