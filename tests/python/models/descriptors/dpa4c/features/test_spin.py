# SPDX-License-Identifier: LGPL-3.0-or-later
"""Magnetic symmetries and explicit spin interaction sums."""

import math

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.moments.spin import (
    SpinChannels,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from tests.cases.data.spin import (
    tetrahedral_spin_configurations,
)
from tests.cases.model_inputs.dpa4c import (
    activate_blocks,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    SPIN_CONFIG,
    make_spin_descriptor,
    orthogonal_matrix,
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


def spin_reference_terms(
    descriptor: DescrptDPA4C,
    graph: NeighborGraph,
    atype: torch.Tensor,
    spin: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Evaluate the two-body spin sums the readout is meant to reproduce.

    The reference reconstructs the edge stage from the descriptor's own
    modules rather than from the moments, so a layout error cannot cancel
    between the two sides of the comparison.
    """
    masked = descriptor.spin.conditioned_spin(spin, atype)
    source, destination = graph.edge_index[0], graph.edge_index[1]
    edge_vec = graph.edge_vec
    distance = torch.sqrt(
        torch.sum(edge_vec * edge_vec, dim=-1, keepdim=True) + descriptor._EPS**2
    )
    direction = edge_vec / distance
    center, neighbor = atype[destination], atype[source]
    real = (center < descriptor.ntypes) & (neighbor < descriptor.ntypes)
    envelope = descriptor.edge_envelope(distance)[:, 0] * (graph.edge_mask & real)
    radial = descriptor.radial_embedding(descriptor.radial_basis(distance))
    scale, shift, _, spin_scale, spin_shift = descriptor.pair_film(
        descriptor.type_embedding()
    )
    pair = center * (descriptor.ntypes + 1) + neighbor
    channels = descriptor.spin_channels
    weight = (radial[:, :channels] * spin_scale[pair] + spin_shift[pair]) * (
        envelope * envelope
    )[:, None]
    amplitude = (radial * scale[pair] + shift[pair]) * envelope[:, None]

    center_spin = masked[destination]
    neighbor_spin = masked[source]
    dot = torch.sum(center_spin * neighbor_spin, dim=-1)
    projection = torch.sum(center_spin * direction, dim=-1)
    neighbor_projection = torch.sum(neighbor_spin * direction, dim=-1)
    direction_norm = torch.sum(direction * direction, dim=-1)
    center_norm = torch.sum(center_spin * center_spin, dim=-1)
    neighbor_norm = torch.sum(neighbor_spin * neighbor_spin, dim=-1)

    nodes = atype.shape[0]

    def reduce(values: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [values[destination == node].sum(dim=0) for node in range(nodes)]
        )

    return {
        # Neighbor spin moments carry two envelope factors. Their squared
        # mass sets the angular divisor, including the fixed density floor.
        "divisor": torch.sqrt(reduce(envelope[:, None] ** 4)[:, 0] + 0.25),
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


def vector_gram_selectors(descriptor: DescrptDPA4C) -> dict[str, torch.Tensor]:
    """Return boolean column selectors of the joint degree-one spin Gram.

    The block holds the on-site moment, the ``spin_channels`` isotropic
    neighbour channels and the ``spin_channels`` bond-projected ones, in that
    order, so the entries of each physical interaction are addressed by their
    channel coordinates rather than by a hard-coded offset.
    """
    channels = descriptor.spin_channels
    width = descriptor.spin.vector_width
    row, column = torch.triu_indices(width, width)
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
        self.spin = torch.from_numpy(rng.normal(size=(SPIN_ATYPE.size, 3)))
        self.coord = torch.from_numpy(SPIN_COORD)
        self.atype = torch.from_numpy(SPIN_ATYPE).flatten()
        self.graph = build_neighbor_graph(
            self.coord,
            self.atype[None],
            None,
            self.descriptor.get_rcut(),
        )

    def evaluate(self, spin: torch.Tensor | None) -> torch.Tensor:
        return self.descriptor.call_graph(self.graph, self.atype, spin=spin).invariant

    def test_closed_gate_erases_the_whole_branch(self) -> None:
        """A closed gate zeroes every family, for arbitrary moments.

        Zero moments are not the spin-free reference here: the magnetic
        effective coordination weighs the per-type mask rather than the
        moment, so it survives ``s = 0`` and naming a type magnetic moves the
        descriptor on its own. Only the gate removes that term as well.
        """
        assert torch.any(
            self.evaluate(torch.zeros_like(self.spin))[
                :, self.descriptor.spin_output_slice()
            ]
        )
        self.descriptor = DescrptDPA4C(**SPIN_CONFIG)
        assert not torch.count_nonzero(self.descriptor.spin.spin_gate)
        for moments in (self.spin, torch.zeros_like(self.spin)):
            assert not torch.count_nonzero(
                self.evaluate(moments)[:, self.descriptor.spin_output_slice()]
            )

    @torch.no_grad()
    def test_invariants_are_linear_in_the_gate(self) -> None:
        """Linearity is what leaves the closed gate a nonzero gradient.

        A factor applied to the conditioned moment instead would reach the
        degree-one Grams squared and the quadrupole Grams to the fourth
        power, so its derivative would vanish with the gate itself.
        """
        unit = self.evaluate(self.spin)[:, self.descriptor.spin_output_slice()]
        for gate in (0.25, -1.5, 3.0):
            self.descriptor.spin.spin_gate[...] = gate
            torch.testing.assert_close(
                self.evaluate(self.spin)[:, self.descriptor.spin_output_slice()],
                gate * unit,
                rtol=1e-12,
                atol=1e-14,
            )

    def test_axial_o3_invariance_including_reflections(self) -> None:
        # Spin is an axial vector, so an improper transformation rotates it
        # and flips its sign. Because every emitted coordinate has even spin
        # order the descriptor is additionally invariant under the polar
        # convention, which this test also pins.
        rng = np.random.default_rng(11)
        reference = self.evaluate(self.spin)
        for determinant in (1.0, -1.0):
            orthogonal = torch.from_numpy(orthogonal_matrix(rng, determinant))
            rotated = build_neighbor_graph(
                self.coord @ orthogonal.T,
                self.atype[None],
                None,
                self.descriptor.get_rcut(),
            )
            polar = self.spin @ orthogonal.T
            for spin in (polar,) if determinant == 1 else (-polar, polar):
                output = self.descriptor.call_graph(
                    rotated, self.atype, spin=spin
                ).invariant
                torch.testing.assert_close(output, reference, atol=1e-12, rtol=1e-12)

    def test_time_reversal_is_exact(self) -> None:
        # Every spin family has even spin order, so a global moment flip is a
        # bitwise symmetry rather than an approximate one.
        assert torch.equal(
            self.evaluate(self.spin),
            self.evaluate(-self.spin),
        )

    def test_further_block_carries_the_spin_moments(self) -> None:
        multi_block = make_spin_descriptor(rcut=[3.0, 2.5], n_blocks=2)
        torch.testing.assert_close(
            multi_block.call_graph(self.graph, self.atype, spin=self.spin).invariant,
            self.evaluate(self.spin),
            atol=1e-14,
            rtol=0.0,
        )
        activate_blocks(multi_block, seed=97)
        reference = multi_block.call_graph(
            self.graph, self.atype, spin=self.spin
        ).invariant
        assert (reference - self.evaluate(self.spin)).abs().max() > 1e-3
        # The state reads the spin invariants, which have even spin order, so
        # the multi-block descriptor keeps time reversal and axial O(3) symmetry.
        geometry = slice(None, multi_block.spin_output_slice().start)
        altered = self.spin * 1.5
        assert torch.equal(
            self.evaluate(altered)[:, geometry], self.evaluate(self.spin)[:, geometry]
        )
        changed = multi_block.call_graph(self.graph, self.atype, spin=altered).invariant
        assert not torch.allclose(reference[:, geometry], changed[:, geometry])
        assert torch.equal(
            multi_block.call_graph(self.graph, self.atype, spin=-self.spin).invariant,
            reference,
        )
        rng = np.random.default_rng(13)
        orthogonal = torch.from_numpy(orthogonal_matrix(rng, -1.0))
        rotated = build_neighbor_graph(
            self.coord @ orthogonal.T, self.atype[None], None, multi_block.get_rcut()
        )
        torch.testing.assert_close(
            multi_block.call_graph(
                rotated,
                self.atype,
                spin=-self.spin @ orthogonal.T,
            ).invariant,
            reference,
            atol=1e-12,
            rtol=1e-12,
        )

    def test_non_magnetic_types_are_ignored_bitwise(self) -> None:
        # The per-type gate is multiplicative, so a non-magnetic atom has no
        # spin degree of freedom at any derivative order rather than merely a
        # vanishing one.
        polluted = self.spin.clone()
        polluted[self.atype == 1] += 7.0
        assert torch.equal(
            self.evaluate(self.spin),
            self.evaluate(polluted),
        )

    def test_spin_coordinates_vanish_with_the_moments(self) -> None:
        block = self.evaluate(torch.zeros_like(self.spin))[
            :, self.descriptor.spin_output_slice()
        ]
        # Every family except the trailing magnetic coordination reads the
        # spin value and is therefore exactly zero without moments.
        channels = self.descriptor.spin_channels
        assert torch.equal(
            block[:, :-channels],
            torch.zeros_like(block[:, :-channels]),
        )
        assert torch.any(block[:, -channels:] != 0.0)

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
            coord = self.coord.clone()
            coord[0, 2] = coord.new_tensor([self.descriptor._EPS, 0.0, 0.0])
            self.graph = build_neighbor_graph(
                coord, self.atype[None], None, self.descriptor.get_rcut()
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
            torch.testing.assert_close(
                vector_gram[:, selector[name]],
                math.sqrt(2.0) * (vector_weight / divisor)[:, None] * reference[name],
                atol=1e-12,
                rtol=1e-12,
            )
        assert not torch.allclose(
            reference["two_ion_anisotropy"],
            reference["heisenberg"],
        )

        offset = spin.vector_gram_index.shape[0]
        quadrupole_gram = block[
            :, offset : offset + spin.quadrupole_gram_index.shape[0]
        ]
        # The on-site self-term is not emitted, so the on-site x neighbour
        # entry leads the quadrupole block.
        torch.testing.assert_close(
            quadrupole_gram[:, 0:1],
            math.sqrt(2.0)
            * (quadrupole_weight / divisor)[:, None]
            * reference["biquadratic"],
            atol=1e-12,
            rtol=1e-12,
        )

        offset += spin.quadrupole_gram_index.shape[0]
        degree_two = self.descriptor.degree_channels[2]
        cross = block[:, offset : offset + spin.quadrupole_width * degree_two].reshape(
            -1, spin.quadrupole_width, degree_two
        )
        torch.testing.assert_close(
            cross[:, 0, :],
            (quadrupole_weight / divisor)[:, None] * reference["anisotropy"],
            atol=1e-12,
            rtol=1e-12,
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

    @torch.no_grad()
    def test_serialization_roundtrip_preserves_spin(self) -> None:
        self.descriptor.spin.spin_gate.fill_(0.42)
        self.descriptor.spin.set_spin_reference(np.array([1.7, 1.0, 1.0]))
        restored = DescrptDPA4C.deserialize(self.descriptor.serialize())
        assert restored.use_spin == [True, False]
        assert restored.supports_native_spin()
        assert torch.equal(restored.spin.spin_gate, self.descriptor.spin.spin_gate)
        assert torch.equal(
            restored.spin.spin_reference,
            self.descriptor.spin.spin_reference,
        )
        torch.testing.assert_close(
            restored.call_graph(self.graph, self.atype, spin=self.spin).invariant,
            self.evaluate(self.spin),
            atol=1e-14,
            rtol=1e-12,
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
    coord = torch.from_numpy(coord) / 2
    direction = coord[0, 1:] / 1.5
    atype = torch.zeros((1, 5), dtype=torch.long)
    graph = build_neighbor_graph(
        coord,
        atype,
        None,
        descriptor.get_rcut(),
    )
    flat_atype = atype.reshape(-1)

    spin = torch.from_numpy(np.random.default_rng(3).normal(size=(5, 3)))
    relabelled = spin.clone()
    relabelled[1:] = spin[[2, 3, 4, 1]]

    def pseudo_dipolar(moments: torch.Tensor) -> float:
        return float(
            torch.sum(
                (moments[0] @ direction.T)
                * torch.einsum("jd,jd->j", moments[1:], direction)
            )
        )

    assert abs(pseudo_dipolar(spin) - pseudo_dipolar(relabelled)) > 1.0e-2

    reference = descriptor.call_graph(graph, flat_atype, spin=spin).invariant
    permuted = descriptor.call_graph(graph, flat_atype, spin=relabelled).invariant

    # The geometry is untouched, so the whole geometric block is unchanged.
    section = descriptor.spin_output_slice()
    geometry = section.start
    torch.testing.assert_close(
        permuted[:, :geometry],
        reference[:, :geometry],
        atol=1e-13,
        rtol=1e-12,
    )

    # Inside the spin block only the entries that touch the bond-projected
    # channels may move: every other family reads the moments through a
    # permutation-symmetric sum over the equidistant shell.
    before = reference[0, section]
    after = permuted[0, section]
    bond = torch.zeros_like(before, dtype=torch.bool)
    gram_width = descriptor.spin.vector_gram_index.shape[0]
    bond[:gram_width] = vector_gram_selectors(descriptor)["bond"]
    torch.testing.assert_close(after[~bond], before[~bond], atol=1e-13, rtol=1e-12)
    assert (after[bond] - before[bond]).abs().max() > 1.0e-2


def test_periodic_cell_spin_matches_its_supercell() -> None:
    """A periodic magnetic cell agrees with its own doubled cell.

    The graph builder folds every periodic image onto its local owner through
    ``src = mapping[neighbor]``, so a cell narrower than the cutoff produces
    edges whose source is the centre itself and edges that reach one owner
    several times. Both are exercised here and by nothing else in this file.
    """
    descriptor = make_spin_descriptor()
    cell = 2.9
    coord = torch.tensor([[[0.0, 0.0, 0.0], [1.45, 1.45, 0.2]]], dtype=torch.float64)
    atype = torch.tensor([[0, 1]])
    box = torch.eye(3, dtype=torch.float64).reshape(1, 9) * cell
    spin = torch.from_numpy(np.random.default_rng(13).normal(size=(2, 3)))

    graph = build_neighbor_graph(
        coord,
        atype,
        box,
        descriptor.get_rcut(),
    )
    source, destination = graph.edge_index[0], graph.edge_index[1]
    assert torch.any((source == destination) & graph.edge_mask)

    super_box = box.clone()
    super_box[0, 0] = 2.0 * cell
    super_graph = build_neighbor_graph(
        torch.cat([coord, coord + coord.new_tensor([cell, 0.0, 0.0])], dim=1),
        atype.repeat(1, 2),
        super_box,
        descriptor.get_rcut(),
    )

    reference = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    doubled = descriptor.call_graph(
        super_graph,
        atype.repeat(1, 2).reshape(-1),
        spin=spin.repeat(2, 1),
    ).invariant
    torch.testing.assert_close(
        doubled,
        reference.repeat(2, 1),
        atol=1e-11,
        rtol=1e-12,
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
    scale, shift, _mixing, spin_scale, spin_shift = descriptor.pair_film(
        descriptor.type_embedding()
    )
    assert 0.9 <= scale.square().mean().sqrt() <= 1.1
    assert shift.square().mean().sqrt() > 0.1
    for table in (spin_scale, spin_shift):
        # The anchor fixes the magnitude of every channel, so the scale holds
        # entry by entry rather than only in the aggregate.
        assert table.abs().min() >= 0.3
        assert table.abs().max() <= 0.7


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
        _scale, _shift, _mixing, spin_scale, spin_shift = descriptor.pair_film(
            descriptor.type_embedding()
        )
        for seen, table in zip(signs, (spin_scale, spin_shift), strict=True):
            # Compare the same ordered pair and channel across draws.
            seen.add(table[0, 0].sign().item())
    assert all(seen == {-1.0, 1.0} for seen in signs)


@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_native_spin_modes_preserve_signed_exchange(spin_mode: str) -> None:
    descriptor = make_spin_descriptor(spin_mode=spin_mode)
    coord = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]]], dtype=torch.float64)
    atype = torch.zeros((1, 2), dtype=torch.long)
    graph = build_neighbor_graph(coord, atype, None, descriptor.get_rcut())
    spin = torch.tensor([[0.3, 0.4, 0.5], [0.3, 0.4, 0.5]], dtype=torch.float64)
    parallel = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    spin[1] *= -1.0
    antiparallel = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    # The first off-diagonal vector Gram is linear in the signed pair exchange.
    exchange_index = descriptor.readout.get_dim_out() + 1
    assert parallel[:, exchange_index].abs().max() > 1e-8
    torch.testing.assert_close(
        antiparallel[:, exchange_index],
        -parallel[:, exchange_index],
        atol=1e-12,
        rtol=1e-12,
    )
    restored = DescrptDPA4C.deserialize(descriptor.serialize())
    assert restored.spin_mode == spin_mode
    assert torch.equal(
        restored.call_graph(graph, atype.reshape(-1), spin=spin).invariant, antiparallel
    )


def test_exchange_mode_has_independent_spin_rotations() -> None:
    descriptor = make_spin_descriptor(spin_mode="exchange", rcut=[3.0, 2.5], n_blocks=2)
    activate_blocks(descriptor, seed=97)
    rng = np.random.default_rng(71)
    spin = torch.from_numpy(rng.normal(size=(SPIN_ATYPE.size, 3)))
    atype = torch.from_numpy(SPIN_ATYPE)
    graph = build_neighbor_graph(
        torch.from_numpy(SPIN_COORD), atype, None, descriptor.get_rcut()
    )
    rotation = torch.from_numpy(orthogonal_matrix(rng, 1.0))
    reference = descriptor.call_graph(graph, atype.flatten(), spin=spin).invariant
    rotated = descriptor.call_graph(
        graph, atype.flatten(), spin=spin @ rotation.T
    ).invariant
    torch.testing.assert_close(rotated, reference, atol=1e-12, rtol=1e-12)
    assert torch.equal(
        descriptor.call_graph(graph, atype.flatten(), spin=-spin).invariant,
        reference,
    )
    orbit = make_spin_descriptor(spin_mode="orbit")
    assert descriptor.spin.edge_width < orbit.spin.edge_width
    assert descriptor.spin.get_dim_out() < orbit.spin.get_dim_out()


def test_projected_spin_gram_contains_collective_antisymmetric_exchange() -> None:
    channels = SpinChannels(1, [1, 1, 1], [True], spin_mode="orbit", seed=7)
    spin = torch.tensor([[0.2, 0.7, -0.1], [-0.3, 0.1, 0.8]], dtype=torch.float64)
    direction = torch.tensor([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]], dtype=torch.float64)
    atype = torch.zeros(2, dtype=torch.long)
    source = torch.arange(2)

    def cross_neighbor_gram(moment: torch.Tensor) -> torch.Tensor:
        payload = channels.edge_payload(
            moment,
            atype,
            source,
            direction,
            spin.new_ones((2, 1)),
            spin.new_ones(2),
            spin.new_ones((2, 1)),
            spin.new_zeros((2, 1)),
        )
        # The projected family follows M0, Mw and the vector family.
        projected = payload[:, 5:8]
        return projected.sum(dim=0).square().sum() - projected.square().sum()

    antisymmetric = cross_neighbor_gram(spin) - cross_neighbor_gram(spin.flip(0))
    expected = (
        2.0
        * torch.dot(direction[0], direction[1])
        * torch.dot(
            torch.linalg.cross(direction[0], direction[1]),
            torch.linalg.cross(spin[0], spin[1]),
        )
    )
    assert abs(expected) > 1e-3
    torch.testing.assert_close(antisymmetric, expected, atol=1e-14, rtol=1e-12)
