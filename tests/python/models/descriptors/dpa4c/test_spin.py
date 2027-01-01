# SPDX-License-Identifier: LGPL-3.0-or-later
"""Magnetic symmetries and explicit spin interaction sums."""

import math

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.spin import (
    SpinChannels,
)
from deepmd.dpmodel.neighbor import graph as neighbor_graph

from .....cases.models.dpa4 import (
    tetrahedral_spin_configurations,
)
from .support import (
    SPIN_CONFIG,
    make_spin_descriptor,
    orthogonal_matrix,
    randomize_attentions,
)

pytestmark = pytest.mark.cpu_ci

SPIN_COORD = np.array(
    [
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.3, -0.2],
            [-0.5, 1.2, 0.4],
            [0.3, -0.7, 1.5],
            [-0.9, -0.4, -1.0],
            [1.1, -1.2, 0.6],
        ]
    ],
    dtype=np.float64,
)
SPIN_ATYPE = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)


@pytest.mark.parametrize(
    "precision,channels,node_count,n_blocks",
    [
        ("float64", 8, 0, 1),
        ("float32", 32, 0, 2),
        ("float32", 32, 2, 1),
        ("float64", 8, 2, 2),
        ("float64", 32, 0, 1),
        ("float32", 8, 2, 2),
    ],
)
def test_native_spin_graph_without_edges(
    precision: str, channels: int, node_count: int, n_blocks: int
) -> None:
    """Both zero-node graphs and isolated atoms retain the feature width."""
    descriptor = make_spin_descriptor(
        precision=precision, channels=channels, n_blocks=n_blocks
    )
    graph = neighbor_graph.NeighborGraph(
        n_node=np.array([node_count], dtype=np.int64),
        n_local=np.array([node_count], dtype=np.int64),
        edge_index=np.empty((2, 0), dtype=np.int64),
        edge_vec=np.empty((0, 3), dtype=precision),
        edge_mask=np.empty((0,), dtype=bool),
    )
    features = descriptor.call_graph(
        graph,
        np.arange(node_count, dtype=np.int64) % 2,
        spin=np.ones((node_count, 3), dtype=precision),
    )
    output, rot_mat = features.invariant, features.rot_mat
    assert output.shape == (node_count, descriptor.get_dim_out())
    assert output.dtype == graph.edge_vec.dtype
    assert np.isfinite(output).all()
    assert rot_mat is None
    if node_count:
        onsite = output[:, descriptor.spin_output_slice()]
        expected = np.zeros_like(onsite)
        expected[0, 0] = 3 * descriptor.spin.adam_spin_vector_weight[0] ** 2
        np.testing.assert_allclose(onsite, expected, rtol=1e-6, atol=0)


def spin_reference_terms(
    descriptor: DescrptDPA4C,
    graph: neighbor_graph.NeighborGraph,
    atype: np.ndarray,
    spin: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate the two-body spin sums the readout is meant to reproduce.

    The reference reconstructs the edge stage from the descriptor's own
    modules rather than from the moments, so a layout error cannot cancel
    between the two sides of the comparison.
    """
    masked = descriptor.spin.conditioned_spin(spin, atype)
    source, destination = graph.edge_index[0], graph.edge_index[1]
    edge_vec = graph.edge_vec
    distance = np.sqrt(
        np.sum(edge_vec * edge_vec, axis=-1, keepdims=True) + descriptor._EPS**2
    )
    direction = edge_vec / distance
    center, neighbor = atype[destination], atype[source]
    real = (center < descriptor.ntypes) & (neighbor < descriptor.ntypes)
    envelope = descriptor.edge_envelope(distance)[:, 0] * (graph.edge_mask & real)
    radial = descriptor.radial_embedding.call(descriptor.radial_basis.call(distance))
    scale, shift, _, spin_scale, spin_shift = descriptor.pair_film.call(
        descriptor.type_embedding.call()
    )
    pair = center * (descriptor.ntypes + 1) + neighbor
    channels = descriptor.spin_channels
    weight = (radial[:, :channels] * spin_scale[pair] + spin_shift[pair]) * (
        envelope * envelope
    )[:, None]
    amplitude = (radial * scale[pair] + shift[pair]) * envelope[:, None]

    center_spin = masked[destination]
    neighbor_spin = masked[source]
    dot = np.sum(center_spin * neighbor_spin, axis=-1)
    projection = np.sum(center_spin * direction, axis=-1)
    neighbor_projection = np.sum(neighbor_spin * direction, axis=-1)
    direction_norm = np.sum(direction * direction, axis=-1)
    center_norm = np.sum(center_spin * center_spin, axis=-1)
    neighbor_norm = np.sum(neighbor_spin * neighbor_spin, axis=-1)

    nodes = atype.shape[0]

    def reduce(values: np.ndarray) -> np.ndarray:
        out = np.zeros((nodes, values.shape[1]), dtype=values.dtype)
        np.add.at(out, destination, values)
        return out

    return {
        # Neighbor spin moments carry two envelope factors. Their squared
        # mass sets the angular divisor, including the fixed density floor.
        "divisor": np.sqrt(reduce(envelope[:, None] ** 4)[:, 0] + 0.25),
        # Heisenberg exchange, one sum per spin channel.
        "heisenberg": reduce(weight * dot[:, None]),
        # Symmetric anisotropic two-ion exchange, one sum per spin channel.
        "two_ion_anisotropy": reduce(
            weight * (projection * neighbor_projection)[:, None]
        ),
        # Biquadratic exchange from the leading spin channel only, which is
        # the one the neighbour quadrupole family reads.
        "biquadratic": reduce(
            weight[:, :1]
            * (0.5 * (3.0 * dot * dot - center_norm * neighbor_norm))[:, None]
        ),
        # Single-ion anisotropy against every geometric degree-two channel.
        "anisotropy": reduce(
            amplitude[:, : descriptor.degree_channels[2]]
            * envelope[:, None]
            * (0.5 * (3.0 * projection * projection - center_norm * direction_norm))[
                :, None
            ]
        ),
    }


def vector_gram_selectors(descriptor: DescrptDPA4C) -> dict[str, np.ndarray]:
    """Return boolean column selectors of the joint degree-one spin Gram.

    The block holds the on-site moment, the ``spin_channels`` isotropic
    neighbour channels and the ``spin_channels`` bond-projected ones, in that
    order, so the entries of each physical interaction are addressed by their
    channel coordinates rather than by a hard-coded offset.
    """
    channels = descriptor.spin_channels
    row, column = np.triu_indices(descriptor.spin.vector_width)
    return {
        "heisenberg": (row == 0) & (column >= 1) & (column <= channels),
        "two_ion_anisotropy": (row == 0) & (column > channels),
        "bond": (row > channels) | (column > channels),
    }


class TestSpin:
    """Probe each branch with the same six-site magnetic cluster."""

    def setup_method(self) -> None:
        self.descriptor = make_spin_descriptor()
        rng = np.random.default_rng(5)
        self.spin = rng.normal(size=(SPIN_ATYPE.size, 3))
        self.graph = neighbor_graph.build_neighbor_graph(
            SPIN_COORD,
            SPIN_ATYPE,
            None,
            self.descriptor.get_rcut(),
        )
        self.atype = SPIN_ATYPE.reshape(-1)

    def evaluate(self, spin: np.ndarray | None) -> np.ndarray:
        return self.descriptor.call_graph(self.graph, self.atype, spin=spin).invariant

    def test_closed_gate_erases_the_whole_branch(self) -> None:
        """A closed gate zeroes every family, for arbitrary moments.

        Zero moments are not the spin-free reference here: the magnetic
        effective coordination weighs the per-type mask rather than the
        moment, so it survives ``s = 0`` and naming a type magnetic moves the
        descriptor on its own. Only the gate removes that term as well.
        """
        assert np.any(
            self.evaluate(np.zeros_like(self.spin))[
                :, self.descriptor.spin_output_slice()
            ]
        )
        self.descriptor = DescrptDPA4C(**SPIN_CONFIG)
        np.testing.assert_array_equal(self.descriptor.spin.spin_gate, 0.0)
        for moments in (self.spin, np.zeros_like(self.spin)):
            np.testing.assert_array_equal(
                self.evaluate(moments)[:, self.descriptor.spin_output_slice()], 0.0
            )

    def test_invariants_are_linear_in_the_gate(self) -> None:
        """Linearity is what leaves the closed gate a nonzero gradient.

        A factor applied to the conditioned moment instead would reach the
        degree-one Grams squared and the quadrupole Grams to the fourth
        power, so its derivative would vanish with the gate itself.
        """
        unit = self.evaluate(self.spin)[:, self.descriptor.spin_output_slice()]
        for gate in (0.25, -1.5, 3.0):
            self.descriptor.spin.spin_gate[...] = gate
            np.testing.assert_allclose(
                self.evaluate(self.spin)[:, self.descriptor.spin_output_slice()],
                gate * unit,
                rtol=1e-12,
                atol=1e-14,
                equal_nan=False,
            )

    def test_serialization_carries_the_gate(self) -> None:
        """The gate is trained state and therefore round-trips."""
        self.descriptor.spin.spin_gate[...] = 0.42
        payload = self.descriptor.spin.serialize()
        np.testing.assert_allclose(
            SpinChannels.deserialize(payload).spin_gate,
            0.42,
            rtol=1e-12,
            equal_nan=False,
        )

    def test_axial_o3_invariance_including_reflections(self) -> None:
        # Spin is an axial vector, so an improper transformation rotates it
        # and flips its sign. Because every emitted coordinate has even spin
        # order the descriptor is additionally invariant under the polar
        # convention, which this test also pins.
        rng = np.random.default_rng(11)
        reference = self.evaluate(self.spin)
        for determinant in (1.0, -1.0):
            orthogonal = orthogonal_matrix(rng, determinant)
            rotated = neighbor_graph.build_neighbor_graph(
                SPIN_COORD @ orthogonal.T,
                SPIN_ATYPE,
                None,
                self.descriptor.get_rcut(),
            )
            polar = self.spin @ orthogonal.T
            for spin in (polar,) if determinant == 1 else (-polar, polar):
                output = self.descriptor.call_graph(
                    rotated, self.atype, spin=spin
                ).invariant
                np.testing.assert_allclose(
                    output, reference, atol=1e-12, rtol=1e-12, equal_nan=False
                )

    def test_time_reversal_is_exact(self) -> None:
        # Every spin family has even spin order, so a global moment flip is a
        # bitwise symmetry rather than an approximate one.
        np.testing.assert_array_equal(
            self.evaluate(self.spin),
            self.evaluate(-self.spin),
        )

    def test_further_block_carries_the_spin_moments(self) -> None:
        multi_block = make_spin_descriptor(rcut=[3.0, 2.5], n_blocks=2)
        np.testing.assert_allclose(
            multi_block.call_graph(self.graph, self.atype, spin=self.spin).invariant,
            self.evaluate(self.spin),
            atol=1e-14,
            rtol=0.0,
            equal_nan=False,
        )
        randomize_attentions(multi_block)
        reference = multi_block.call_graph(
            self.graph, self.atype, spin=self.spin
        ).invariant
        assert np.abs(reference - self.evaluate(self.spin)).max() > 1e-3
        # The state reads the spin invariants, which have even spin order, so
        # the multi-block descriptor keeps time reversal and axial O(3) symmetry.
        geometry = slice(None, multi_block.spin_output_slice().start)
        altered = self.spin * 1.5
        np.testing.assert_array_equal(
            self.evaluate(altered)[:, geometry], self.evaluate(self.spin)[:, geometry]
        )
        changed = multi_block.call_graph(self.graph, self.atype, spin=altered).invariant
        assert not np.allclose(reference[:, geometry], changed[:, geometry])
        np.testing.assert_array_equal(
            multi_block.call_graph(self.graph, self.atype, spin=-self.spin).invariant,
            reference,
        )
        rng = np.random.default_rng(13)
        orthogonal = orthogonal_matrix(rng, -1.0)
        rotated = neighbor_graph.build_neighbor_graph(
            SPIN_COORD @ orthogonal.T, SPIN_ATYPE, None, multi_block.get_rcut()
        )
        np.testing.assert_allclose(
            multi_block.call_graph(
                rotated,
                self.atype,
                spin=-self.spin @ orthogonal.T,
            ).invariant,
            reference,
            atol=1e-12,
            rtol=1e-12,
            equal_nan=False,
        )

    def test_non_magnetic_types_are_ignored_bitwise(self) -> None:
        # The per-type gate is multiplicative, so a non-magnetic atom has no
        # spin degree of freedom at any derivative order rather than merely a
        # vanishing one.
        polluted = self.spin.copy()
        polluted[self.atype == 1] += 7.0
        np.testing.assert_array_equal(
            self.evaluate(self.spin),
            self.evaluate(polluted),
        )

    def test_spin_coordinates_vanish_with_the_moments(self) -> None:
        block = self.evaluate(np.zeros_like(self.spin))[
            :, self.descriptor.spin_output_slice()
        ]
        # Every family except the trailing magnetic coordination reads the
        # spin value and is therefore exactly zero without moments.
        channels = self.descriptor.spin_channels
        np.testing.assert_array_equal(
            block[:, :-channels],
            np.zeros_like(block[:, :-channels]),
        )
        assert np.any(block[:, -channels:] != 0.0)

    def test_a_missing_moment_is_rejected(self) -> None:
        # A vanishing moment and an absent one are different states: the
        # first is a demagnetized configuration, the second is a missing
        # input whose magnetic force would be silently zero.
        with pytest.raises(ValueError, match="requires a per-node magnetic"):
            self.evaluate(None)

    @pytest.mark.parametrize("short_bond", [False, True])
    def test_two_body_terms_are_exactly_representable(self, short_bond: bool) -> None:
        """Each sum includes its center weight and neighborhood normalization."""
        if short_bond:
            # At r = eps the regularized direction has squared norm 1/2.
            coord = SPIN_COORD.copy()
            coord[0, 2] = [self.descriptor._EPS, 0.0, 0.0]
            self.graph = neighbor_graph.build_neighbor_graph(
                coord, SPIN_ATYPE, None, self.descriptor.get_rcut()
            )
        spin = self.descriptor.spin
        reference = spin_reference_terms(
            self.descriptor,
            self.graph,
            self.atype,
            self.spin,
        )
        block = self.evaluate(self.spin)[:, self.descriptor.spin_output_slice()]
        divisor = reference["divisor"]
        vector_weight = spin.adam_spin_vector_weight[self.atype]
        quadrupole_weight = spin.adam_spin_quadrupole_weight[self.atype]

        vector_gram = block[:, : spin.vector_gram_index.shape[0]]
        selector = vector_gram_selectors(self.descriptor)
        # The projected family spans the pseudo-dipolar interaction
        # sum_j K(r_ij) (s_i.u_ij)(s_j.u_ij) independently of exchange.
        for name in ("heisenberg", "two_ion_anisotropy"):
            np.testing.assert_allclose(
                vector_gram[:, selector[name]],
                math.sqrt(2.0) * (vector_weight / divisor)[:, None] * reference[name],
                atol=1e-12,
                rtol=1e-12,
                equal_nan=False,
            )
        assert not np.allclose(
            reference["two_ion_anisotropy"],
            reference["heisenberg"],
        )

        offset = spin.vector_gram_index.shape[0]
        quadrupole_gram = block[
            :, offset : offset + spin.quadrupole_gram_index.shape[0]
        ]
        # The on-site self-term is not emitted, so the on-site x neighbour
        # entry leads the quadrupole block.
        np.testing.assert_allclose(
            quadrupole_gram[:, 0:1],
            math.sqrt(2.0)
            * (quadrupole_weight / divisor)[:, None]
            * reference["biquadratic"],
            atol=1e-12,
            rtol=1e-12,
            equal_nan=False,
        )

        offset += spin.quadrupole_gram_index.shape[0]
        degree_two = self.descriptor.degree_channels[2]
        cross = block[:, offset : offset + spin.quadrupole_width * degree_two].reshape(
            -1, spin.quadrupole_width, degree_two
        )
        np.testing.assert_allclose(
            cross[:, 0, :],
            (quadrupole_weight / divisor)[:, None] * reference["anisotropy"],
            atol=1e-12,
            rtol=1e-12,
            equal_nan=False,
        )

    def test_output_width_matches_the_spin_layout(self) -> None:
        spin = self.descriptor.spin
        channels = self.descriptor.spin_channels
        # The degree-one block carries the on-site moment plus the isotropic
        # and bond-projected neighbour channels. The quadrupole Gram omits its
        # on-site self-term, which the identity |B_2(s)|^2 = |s|^4 makes a
        # function of the vector self-term.
        width = 1 + 2 * channels
        assert spin.vector_width == width
        expected = (
            width * (width + 1) // 2
            + 2
            + 2 * self.descriptor.degree_channels[2]
            + 2 * channels
        )
        assert spin.get_dim_out() == expected
        start = self.descriptor.readout.get_dim_out()
        assert self.descriptor.spin_output_slice() == slice(start, start + expected)
        assert self.evaluate(self.spin).shape[1] == self.descriptor.get_dim_out()
        assert (
            self.descriptor.get_dim_out()
            == make_spin_descriptor(use_spin=None).get_dim_out() + expected
        )

    def test_serialization_roundtrip_preserves_spin(self) -> None:
        self.descriptor.spin.set_spin_reference(np.array([1.7, 1.0, 1.0]))
        restored = DescrptDPA4C.deserialize(self.descriptor.serialize())
        assert restored.use_spin == [True, False]
        assert restored.supports_native_spin()
        np.testing.assert_array_equal(
            restored.spin.spin_reference,
            self.descriptor.spin.spin_reference,
        )
        np.testing.assert_allclose(
            restored.call_graph(self.graph, self.atype, spin=self.spin).invariant,
            self.evaluate(self.spin),
            atol=1e-14,
            rtol=1e-12,
            equal_nan=False,
        )

    def test_sharing_rejects_a_different_spin_configuration(self) -> None:
        with pytest.raises(
            ValueError, match=r"DPA4C sharing requires matching.*use_spin"
        ):
            self.descriptor.share_params(make_spin_descriptor(use_spin=None), 0)


def test_permuting_equidistant_moments_moves_the_descriptor() -> None:
    """Relabelling equidistant neighbours must reach the output.

    Four identical neighbours sit at one distance from the centre, so every
    radial spin family sees the same amplitude on every bond and is blind to
    which moment sits on which bond. The physical pseudo-dipolar sum
    ``sum_j (s_i.u_ij)(s_j.u_ij)`` is not blind to it, and the bond-projected
    family is what carries that dependence into the readout.
    """
    descriptor = make_spin_descriptor(ntypes=1, use_spin=[True])
    # Halving the star keeps all four radial amplitudes bitwise equal.
    coord, _, _, _ = tetrahedral_spin_configurations()
    coord = coord / 2
    direction = coord[0, 1:] / 1.5
    atype = np.zeros((1, 5), dtype=np.int64)
    graph = neighbor_graph.build_neighbor_graph(
        coord,
        atype,
        None,
        descriptor.get_rcut(),
    )
    flat_atype = atype.reshape(-1)

    spin = np.random.default_rng(3).normal(size=(5, 3))
    relabelled = spin.copy()
    relabelled[1:] = spin[[2, 3, 4, 1]]

    def pseudo_dipolar(moments: np.ndarray) -> float:
        return float(
            np.sum(
                (moments[0] @ direction.T)
                * np.einsum("jd,jd->j", moments[1:], direction)
            )
        )

    assert abs(pseudo_dipolar(spin) - pseudo_dipolar(relabelled)) > 1.0e-2

    reference = descriptor.call_graph(graph, flat_atype, spin=spin).invariant
    permuted = descriptor.call_graph(graph, flat_atype, spin=relabelled).invariant

    # The geometry is untouched, so the whole geometric block is unchanged.
    section = descriptor.spin_output_slice()
    geometry = section.start
    np.testing.assert_allclose(
        permuted[:, :geometry],
        reference[:, :geometry],
        atol=1e-13,
        rtol=1e-12,
        equal_nan=False,
    )

    # Inside the spin block only the entries that touch the bond-projected
    # channels may move: every other family reads the moments through a
    # permutation-symmetric sum over the equidistant shell.
    before = reference[0, section]
    after = permuted[0, section]
    bond = np.zeros(before.shape, dtype=bool)
    gram_width = descriptor.spin.vector_gram_index.shape[0]
    bond[:gram_width] = vector_gram_selectors(descriptor)["bond"]
    np.testing.assert_allclose(
        after[~bond], before[~bond], atol=1e-13, rtol=1e-12, equal_nan=False
    )
    assert np.abs(after[bond] - before[bond]).max() > 1.0e-2


def test_periodic_cell_spin_matches_its_supercell() -> None:
    """A periodic magnetic cell agrees with its own doubled cell.

    The graph builder folds every periodic image onto its local owner through
    ``src = mapping[neighbor]``, so a cell narrower than the cutoff produces
    edges whose source is the centre itself and edges that reach one owner
    several times. Both are exercised here and by nothing else in this file.
    """
    descriptor = make_spin_descriptor()
    cell = 2.9
    coord = np.array([[[0.0, 0.0, 0.0], [1.45, 1.45, 0.2]]])
    atype = np.array([[0, 1]], dtype=np.int64)
    box = np.array([[cell, 0.0, 0.0, 0.0, cell, 0.0, 0.0, 0.0, cell]])
    spin = np.random.default_rng(13).normal(size=(2, 3))

    graph = neighbor_graph.build_neighbor_graph(
        coord,
        atype,
        box,
        descriptor.get_rcut(),
    )
    source, destination = graph.edge_index[0], graph.edge_index[1]
    assert np.any((source == destination) & graph.edge_mask)

    super_box = box.copy()
    super_box[0, 0] = 2.0 * cell
    super_graph = neighbor_graph.build_neighbor_graph(
        np.concatenate([coord, coord + np.array([cell, 0.0, 0.0])], axis=1),
        np.concatenate([atype, atype], axis=1),
        super_box,
        descriptor.get_rcut(),
    )

    reference = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    doubled = descriptor.call_graph(
        super_graph,
        np.concatenate([atype, atype], axis=1).reshape(-1),
        spin=np.concatenate([spin, spin], axis=0),
    ).invariant
    np.testing.assert_allclose(
        doubled,
        np.concatenate([reference, reference], axis=0),
        atol=1e-11,
        rtol=1e-12,
        equal_nan=False,
    )


@pytest.mark.parametrize("channels", [8, 32, 128])
def test_ordered_spin_tables_start_at_a_usable_scale(channels: int) -> None:
    """Both spin tables must start near the scale of the geometric ones.

    The geometric heads are structurally anchored, so they start at a
    root-mean-square of one and one quarter respectively. The spin heads may
    not be anchored on a constant, because an exchange amplitude is signed,
    and the descriptor calibration freezes a preconditioner at whatever scale
    it measures. A spin table emerging from the bias-free trunk alone would
    fix that preconditioner orders of magnitude below the block it belongs to.
    """
    descriptor = make_spin_descriptor(
        channels=channels,
        ntypes=4,
        n_radial=12,
        use_spin=[True, True, False, False],
    )
    scale, shift, _mixing, spin_scale, spin_shift = descriptor.pair_film.call(
        descriptor.type_embedding.call()
    )
    assert 0.9 <= float(np.sqrt(np.mean(np.square(scale)))) <= 1.1
    assert float(np.sqrt(np.mean(np.square(shift)))) > 0.1
    for table in (spin_scale, spin_shift):
        # The anchor fixes the magnitude of every channel, so the scale holds
        # entry by entry rather than only in the aggregate.
        assert float(np.abs(table).min()) >= 0.3
        assert float(np.abs(table).max()) <= 0.7


def test_ordered_spin_tables_do_not_anchor_their_sign() -> None:
    """The exchange amplitude of an ordered pair may take either sign.

    The geometric scale is anchored on the constant one and is therefore
    strictly positive by construction. The spin tables carry no such bias: a
    ferromagnetic and an antiferromagnetic pair are equally reachable from the
    initialization, so both signs occur across seeds.
    """
    signs: tuple[set[float], set[float]] = (set(), set())
    for seed in range(5):
        descriptor = make_spin_descriptor(seed=seed)
        _scale, _shift, _mixing, spin_scale, spin_shift = descriptor.pair_film.call(
            descriptor.type_embedding.call()
        )
        for seen, table in zip(signs, (spin_scale, spin_shift), strict=True):
            # Compare the same ordered pair and channel across draws.
            seen.add(np.sign(table[0, 0]))
    assert all(seen == {-1.0, 1.0} for seen in signs)


@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_native_spin_modes_preserve_signed_exchange(spin_mode: str) -> None:
    descriptor = make_spin_descriptor(spin_mode=spin_mode)
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]]])
    atype = np.zeros((1, 2), dtype=np.int64)
    graph = neighbor_graph.build_neighbor_graph(
        coord, atype, None, descriptor.get_rcut()
    )
    spin = np.array([[0.3, 0.4, 0.5], [0.3, 0.4, 0.5]])
    parallel = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    spin[1] *= -1.0
    antiparallel = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    # The first off-diagonal vector Gram is linear in the signed pair exchange.
    exchange_index = descriptor.readout.get_dim_out() + 1
    assert np.max(np.abs(parallel[:, exchange_index])) > 1e-8
    np.testing.assert_allclose(
        antiparallel[:, exchange_index],
        -parallel[:, exchange_index],
        atol=1e-12,
        rtol=1e-12,
        equal_nan=False,
    )
    restored = DescrptDPA4C.deserialize(descriptor.serialize())
    assert restored.spin_mode == spin_mode
    np.testing.assert_array_equal(
        restored.call_graph(graph, atype.reshape(-1), spin=spin).invariant, antiparallel
    )


def test_exchange_mode_has_independent_spin_rotations() -> None:
    descriptor = make_spin_descriptor(spin_mode="exchange", rcut=[3.0, 2.5], n_blocks=2)
    randomize_attentions(descriptor)
    rng = np.random.default_rng(71)
    spin = rng.normal(size=(SPIN_ATYPE.size, 3))
    graph = neighbor_graph.build_neighbor_graph(
        SPIN_COORD, SPIN_ATYPE, None, descriptor.get_rcut()
    )
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    reference = descriptor.call_graph(
        graph, SPIN_ATYPE.reshape(-1), spin=spin
    ).invariant
    rotated = descriptor.call_graph(
        graph, SPIN_ATYPE.reshape(-1), spin=spin @ rotation.T
    ).invariant
    np.testing.assert_allclose(
        rotated, reference, atol=1e-12, rtol=1e-12, equal_nan=False
    )
    np.testing.assert_array_equal(
        descriptor.call_graph(graph, SPIN_ATYPE.reshape(-1), spin=-spin).invariant,
        reference,
    )
    orbit = make_spin_descriptor(spin_mode="orbit")
    assert descriptor.spin.edge_width < orbit.spin.edge_width
    assert descriptor.spin.get_dim_out() < orbit.spin.get_dim_out()


def test_projected_spin_gram_contains_collective_antisymmetric_exchange() -> None:
    channels = SpinChannels(1, [1, 1, 1], [True], spin_mode="orbit", seed=7)
    spin = np.array([[0.2, 0.7, -0.1], [-0.3, 0.1, 0.8]])
    direction = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]])
    atype = np.zeros(2, dtype=np.int64)
    source = np.arange(2, dtype=np.int64)

    def cross_neighbor_gram(moment: np.ndarray) -> float:
        payload = channels.edge_payload(
            moment,
            atype,
            source,
            direction,
            np.ones((2, 1)),
            np.ones(2),
            np.ones((2, 1)),
            np.zeros((2, 1)),
        )
        # The projected family follows M0, Mw and the vector family.
        projected = payload[:, 5:8]
        return float(np.sum(np.sum(projected, axis=0) ** 2) - np.sum(projected**2))

    antisymmetric = cross_neighbor_gram(spin) - cross_neighbor_gram(spin[::-1])
    expected = (
        2.0
        * np.dot(direction[0], direction[1])
        * np.dot(np.cross(direction[0], direction[1]), np.cross(spin[0], spin[1]))
    )
    assert abs(expected) > 1e-3
    np.testing.assert_allclose(
        antisymmetric, expected, atol=1e-14, rtol=1e-12, equal_nan=False
    )
