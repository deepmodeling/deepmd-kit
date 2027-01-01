# SPDX-License-Identifier: LGPL-3.0-or-later
"""Angular moments, invariant contractions and descriptor dimensions."""

from collections import (
    Counter,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.moments.bispectrum import (
    build_bispectrum_layout,
    enumerate_degree_triples,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    build_angular_basis,
    packed_l2_to_stf,
)
from deepmd.dpmodel.math.lebedev import (
    load_lebedev_rule,
)
from tests.cases.data.cluster import (
    five_atom_cluster,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    CONFIG,
    build_graph,
    edge_features,
    evaluate,
)

pytestmark = pytest.mark.cpu_ci


def moment_blocks(
    descriptor: DescrptDPA4C,
    moments: np.ndarray,
) -> list[np.ndarray]:
    """Split flat moments and apply the fixed degree-one/two alignment."""
    readout = descriptor.readout
    blocks = []
    for degree, width in enumerate(descriptor.degree_channels):
        start, end = readout.degree_offsets[degree : degree + 2]
        blocks.append(
            moments[:, start:end].reshape(
                moments.shape[0],
                2 * degree + 1,
                width,
            )
        )
    for degree, projection in enumerate(readout.channel_alignment, start=1):
        blocks[degree] = blocks[degree] + blocks[degree] @ projection.w.numpy()
    return blocks


def projected_blocks(
    descriptor: DescrptDPA4C,
    moments: np.ndarray,
) -> list[np.ndarray]:
    """Build effective low-rank blocks from aligned moments."""
    blocks = moment_blocks(descriptor, moments)
    return [
        block if projection is None else block @ projection.w.numpy()
        for projection, block in zip(
            descriptor.readout.probe_projections,
            blocks[1:],
            strict=True,
        )
    ]


@pytest.mark.parametrize(
    "widths", [[32, 8, 4], [8, 2, 4]], ids=["standard", "wider-l2"]
)
@torch.no_grad()
def test_moments_match_explicit_reference(widths: list[int]) -> None:
    descriptor = DescrptDPA4C(
        **{**CONFIG, "channels": widths[0]}, degree_channels=widths, radial_modes=2
    )
    graph, atype_local = build_graph(descriptor)
    amplitude, basis, envelope = edge_features(descriptor, graph, atype_local)
    dst = graph.edge_index[1]
    n_total = atype_local.shape[0]
    moments, divisors = descriptor.aggregate_moments(
        amplitude,
        basis,
        envelope,
        None,
        None,
        dst,
        n_total,
    )
    assert descriptor.degree_offsets[3] - descriptor.degree_offsets[2] == 5 * widths[2]
    amplitude = amplitude.numpy()
    basis = basis.numpy()
    envelope = envelope.numpy()
    dst = dst.numpy()
    # Scalar edges carry one envelope factor. Higher degrees carry two.
    # Their normalization uses the squared mass of each envelope.
    masses = np.zeros((n_total, 2), dtype=amplitude.dtype)
    np.add.at(masses, dst, np.stack([envelope**2, envelope**4], axis=-1))
    expected_divisors = np.sqrt(masses + 0.25)
    np.testing.assert_allclose(divisors, expected_divisors, atol=2e-13, rtol=2e-13)

    scalar = np.zeros((n_total, descriptor.channels), dtype=amplitude.dtype)
    np.add.at(scalar, dst, amplitude)
    expected = [scalar / expected_divisors[:, :1]]
    for degree in (1, 2):
        width = widths[degree]
        edge_value = (
            amplitude[:, None, :width]
            * basis[:, degree**2 : (degree + 1) ** 2, None]
            * envelope[:, None, None]
        )
        reduced = np.zeros((n_total, 2 * degree + 1, width), dtype=edge_value.dtype)
        np.add.at(reduced, dst, edge_value)
        expected.append(reduced.reshape(n_total, -1) / expected_divisors[:, 1:])
    np.testing.assert_allclose(
        moments, np.concatenate(expected, axis=1), atol=2e-13, rtol=2e-13
    )


@torch.no_grad()
def test_ordered_pair_modulation_follows_the_center_and_neighbor() -> None:
    positions, site_types = five_atom_cluster()
    descriptor = DescrptDPA4C(**CONFIG, radial_modes=2)
    graph, types = build_graph(descriptor, positions[:, :2], site_types[:, :2])
    amplitude, _, envelope = edge_features(descriptor, graph, types)
    # Form the two ordered input pairs explicitly, without the padded pair table.
    embedding = descriptor.type_embedding()[:2]
    pairs = torch.cat((embedding, embedding.flip(0)), dim=1)
    logits = descriptor.pair_film.network(pairs).tanh()
    width = descriptor.channels
    scale, shift, mixing = logits.split((width, width, 2 * width), dim=1)
    radius = torch.from_numpy(positions[0, 1] - positions[0, 0]).norm().reshape(1, 1)
    hidden = descriptor.radial_embedding.call_hidden(descriptor.radial_basis(radius))
    radial = descriptor.radial_embedding.call_output(hidden)
    modes = descriptor.radial_mode_head(hidden)
    expected = (
        radial * (1 + scale)
        + embedding.sum(dim=0)
        + shift
        + torch.einsum("ecr,r->ec", mixing.reshape(2, width, 2), modes[0])
    )
    assert not torch.allclose(expected[0], expected[1])
    centers = graph.edge_index[1, graph.edge_mask]
    torch.testing.assert_close(
        amplitude[graph.edge_mask],
        expected[centers] * envelope[graph.edge_mask, None],
        atol=2e-13,
        rtol=2e-13,
    )


@pytest.mark.parametrize(("radial_modes", "seed"), [(0, 19), (2, 43)])
def test_lmax4_o3_translation_and_permutation_invariance(
    radial_modes: int, seed: int
) -> None:
    positions, site_types = five_atom_cluster()
    descriptor = DescrptDPA4C(
        **{**CONFIG, "channels": 16, "lmax": 4, "seed": seed},
        radial_modes=radial_modes,
    )
    rotation = np.array(
        [
            [-2.0 / 3.0, 2.0 / 15.0, 11.0 / 15.0],
            [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0],
            [1.0 / 3.0, 14.0 / 15.0, 2.0 / 15.0],
        ],
        dtype=np.float64,
    )

    reference = evaluate(descriptor)
    rotated = evaluate(descriptor, positions @ rotation.T)
    reflected_coord = positions.copy()
    reflected_coord[..., 0] *= -1.0
    reflected = evaluate(descriptor, reflected_coord)
    translated = evaluate(
        descriptor,
        positions + np.array([1.7, -0.8, 2.1]),
    )
    permutation = np.array([2, 4, 0, 3, 1])
    permuted = evaluate(
        descriptor,
        positions[:, permutation],
        site_types[:, permutation],
    )

    torch.testing.assert_close(rotated, reference, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(reflected, reference, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(translated, reference, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        permuted,
        reference[:, permutation],
        atol=2e-12,
        rtol=2e-12,
    )


@torch.no_grad()
def test_aligned_grams_match_explicit_contractions() -> None:
    descriptor = DescrptDPA4C(
        rcut=3.0,
        ntypes=1,
        channels=16,
        lmax=4,
        precision="float64",
        seed=29,
    )
    rng = np.random.default_rng(31)
    moments = rng.normal(size=(5, descriptor.readout.degree_offsets[-1]))
    output = descriptor.readout(torch.from_numpy(moments)).numpy()
    blocks = moment_blocks(descriptor, moments)

    cursor = descriptor.channels
    for block, width in zip(
        blocks[1:],
        descriptor.degree_channels[1:],
        strict=True,
    ):
        gram = np.transpose(block, (0, 2, 1)) @ block
        row, column = np.triu_indices(width)
        expected = gram[:, row, column]
        expected *= np.where(row == column, 1.0, np.sqrt(2.0))[None, :]
        actual = output[:, cursor : cursor + row.size]
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)
        # The off-diagonal scale exists to make the half-vectorization
        # norm preserving, so assert that property rather than the
        # constant the implementation happens to use.
        np.testing.assert_allclose(
            np.sum(actual**2, axis=1),
            np.sum(gram**2, axis=(1, 2)),
            atol=1e-12,
            rtol=1e-12,
        )
        cursor += row.size
    assert cursor == descriptor.channels + descriptor.readout.gram_index.numel()


@torch.no_grad()
def test_bispectrum_and_quartic_match_explicit_references() -> None:
    descriptor = DescrptDPA4C(
        rcut=3.0,
        ntypes=1,
        channels=32,
        lmax=4,
        precision="float64",
        seed=37,
    )
    rng = np.random.default_rng(37)
    moments = rng.normal(size=(3, descriptor.readout.degree_offsets[-1]))
    output = descriptor.readout(torch.from_numpy(moments)).numpy()
    projected = projected_blocks(descriptor, moments)

    expected_parts = []
    for triple_index, degrees in enumerate(descriptor.readout.degree_triples):
        coupling_start, coupling_end = descriptor.readout.coupling_offsets[
            triple_index : triple_index + 2
        ]
        coupling = (
            descriptor.readout.bispectrum_coupling[coupling_start:coupling_end]
            .numpy()
            .reshape(*(2 * degree + 1 for degree in degrees))
        )
        full = np.einsum(
            "ijk,nia,njb,nkc->nabc",
            coupling,
            projected[degrees[0] - 1],
            projected[degrees[1] - 1],
            projected[degrees[2] - 1],
            optimize=True,
        )
        # Channel tuples from equal-degree axes form one orbit under permutation.
        # The first tuple in lexicographic order is its representative.
        groups: Counter = Counter()
        for channels in np.ndindex(full.shape[1:]):
            key = tuple(sorted(zip(degrees, channels, strict=True)))
            groups[tuple(channel for _, channel in key)] += 1
        reduced = np.stack(
            [
                full[(slice(None), *indices)] * np.sqrt(count)
                for indices, count in groups.items()
            ],
            axis=1,
        )
        full = full.reshape(3, -1)
        # Equal-degree axes emit one representative per orbit. The
        # multiplicity scale exists so that dropping the rest preserves
        # the norm of the full symmetric tensor.
        np.testing.assert_allclose(
            np.sum(reduced**2, axis=1),
            np.sum(full**2, axis=1),
            atol=1e-12,
            rtol=1e-12,
        )
        expected_parts.append(reduced)
    expected_bispectrum = np.concatenate(expected_parts, axis=1)
    bispectrum_start = descriptor.channels + descriptor.readout.gram_index.numel()
    bispectrum_end = bispectrum_start + expected_bispectrum.shape[1]
    np.testing.assert_allclose(
        output[:, bispectrum_start:bispectrum_end],
        expected_bispectrum,
        atol=2e-13,
        rtol=2e-13,
    )

    vectors = np.transpose(projected[0], (0, 2, 1))
    tensors = packed_l2_to_stf(np.transpose(projected[1], (0, 2, 1)))
    tensor_vector = np.matmul(
        tensors[:, :, None, :, :],
        vectors[:, None, :, :, None],
    )[..., 0]
    expected_quartic = np.sum(
        tensor_vector * tensor_vector,
        axis=-1,
    ).reshape(3, -1)
    np.testing.assert_allclose(
        output[:, bispectrum_end:],
        expected_quartic,
        atol=2e-13,
        rtol=2e-13,
    )


def test_addition_theorem_and_parity_through_degree_four() -> None:
    rng = np.random.default_rng(41)
    left = rng.normal(size=(32, 3))
    right = rng.normal(size=(32, 3))
    left /= np.linalg.norm(left, axis=-1, keepdims=True)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    left_basis = build_angular_basis(left, 4)
    right_basis = build_angular_basis(right, 4)
    reflected_basis = build_angular_basis(-left, 4)
    cosine = np.sum(left * right, axis=-1)
    legendre = (
        np.ones_like(cosine),
        cosine,
        0.5 * (3.0 * cosine**2 - 1.0),
        0.5 * (5.0 * cosine**3 - 3.0 * cosine),
        0.125 * (35.0 * cosine**4 - 30.0 * cosine**2 + 3.0),
    )

    for degree in range(5):
        start, end = degree**2, (degree + 1) ** 2
        np.testing.assert_allclose(
            np.sum(
                left_basis[:, start:end] * right_basis[:, start:end],
                axis=1,
            ),
            legendre[degree],
            atol=2e-15,
            rtol=2e-15,
        )
        np.testing.assert_allclose(
            reflected_basis[:, start:end],
            (-1) ** degree * left_basis[:, start:end],
            atol=2e-15,
            rtol=2e-15,
        )


def test_allowed_degree_triples_and_gaunt_couplings() -> None:
    expected_triples = (
        (1, 1, 2),
        (1, 2, 3),
        (1, 3, 4),
        (2, 2, 2),
        (2, 2, 4),
        (2, 3, 3),
        (2, 4, 4),
        (3, 3, 4),
        (4, 4, 4),
    )
    assert enumerate_degree_triples(4) == expected_triples

    layout = build_bispectrum_layout(4, [1, 1, 1, 1])
    points, weights = load_lebedev_rule(17)
    basis = build_angular_basis(points, 4)
    for triple_index, degrees in enumerate(expected_triples):
        start, end = layout.coupling_offsets[triple_index : triple_index + 2]
        coupling = layout.coupling[start:end].reshape(
            *(2 * degree + 1 for degree in degrees)
        )
        degree_1, degree_2, degree_3 = degrees
        reference = np.einsum(
            "n,ni,nj,nk->ijk",
            weights,
            basis[:, degree_1**2 : (degree_1 + 1) ** 2],
            basis[:, degree_2**2 : (degree_2 + 1) ** 2],
            basis[:, degree_3**2 : (degree_3 + 1) ** 2],
            optimize=True,
        )
        reference /= np.linalg.norm(reference)
        first = np.flatnonzero(np.abs(reference) > 1.0e-14)[0]
        if reference.flat[first] < 0.0:
            reference = -reference
        np.testing.assert_allclose(coupling, reference, atol=2e-14, rtol=2e-14)
        np.testing.assert_allclose(np.linalg.norm(coupling), 1.0, atol=1e-15)


def _bispectrum_dimension(lmax: int, ranks: list[int]) -> int:
    """Return the independent bispectrum width from rank combinatorics."""
    dimension = 0
    for degree_1, degree_2, degree_3 in enumerate_degree_triples(lmax):
        rank_1 = ranks[degree_1 - 1]
        rank_2 = ranks[degree_2 - 1]
        rank_3 = ranks[degree_3 - 1]
        if degree_1 == degree_3:
            dimension += rank_1 * (rank_1 + 1) * (rank_1 + 2) // 6
        elif degree_1 == degree_2:
            dimension += rank_1 * (rank_1 + 1) * rank_3 // 2
        elif degree_2 == degree_3:
            dimension += rank_1 * rank_2 * (rank_2 + 1) // 2
        else:
            dimension += rank_1 * rank_2 * rank_3
    return dimension


@pytest.mark.parametrize(
    ("channels", "base_degree_channels", "base_ranks"),
    [
        (8, [8, 4, 4], [4, 2]),
        (16, [16, 4, 4], [4, 2]),
        (32, [32, 8, 4], [4, 2]),
        (64, [64, 8, 4], [4, 2]),
        (128, [128, 16, 8], [8, 2]),
    ],
)
def test_automatic_profiles_and_output_dimensions(
    channels: int,
    base_degree_channels: list[int],
    base_ranks: list[int],
) -> None:
    for lmax in (2, 3, 4):
        descriptor = DescrptDPA4C(
            rcut=3.0,
            ntypes=1,
            channels=channels,
            lmax=lmax,
            radial_modes=3,
        )
        degree_channels = base_degree_channels + [1] * (lmax - 2)
        ranks = base_ranks + [1] * (lmax - 2)
        assert descriptor.degree_channels == degree_channels
        assert descriptor.bispectrum_ranks == ranks

        # The radial function class never enters the descriptor layout. The
        # trailing pair is the two neighborhood masses.
        expected_dim = (
            2 * channels
            + sum(width * (width + 1) // 2 for width in degree_channels[1:])
            + _bispectrum_dimension(lmax, ranks)
            + ranks[0] * ranks[1]
            + 2
        )
        assert descriptor.get_dim_out() == expected_dim
