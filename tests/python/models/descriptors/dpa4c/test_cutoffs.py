# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pair-specific contact clamping and radial derivatives through the cutoffs."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.runtime import (
    env,
)

from .support import (
    CONFIG,
    COORD,
    build_graph,
    edge_features,
    evaluate,
    randomize_attentions,
)
from .tensors import (
    CLAMP,
    tensor_descriptor,
)

CONTACT_CONFIG = {
    **CONFIG,
    "ntypes": 3,
    "type_map": ["O", "H", "C"],
    "lmax": 3,
    "radial_modes": 2,
}
CONTACT_DIRECTION = np.array([0.8, 0.36, -0.48])


@pytest.mark.cpu_ci
class TestContactClamp:
    """The contact clamp freezes the separation a bridged descriptor reads."""

    #: Data edge of the type-0/type-2 pair, in Å; every other pair keeps an
    #: edge below each separation of the test cluster.
    EDGE = 0.8
    INNER = 0.75

    def build(self, **overrides: Any) -> DescrptDPA4C:
        """Build a clamped descriptor whose only acting edge is the 0-2 pair."""
        descriptor = DescrptDPA4C(
            **{**CONTACT_CONFIG, **overrides}, contact_clamp=self.INNER
        )
        edges = descriptor.contact_clamp.edges.copy()
        edges[:-1, :-1] = 0.2
        edges[0, 2] = edges[2, 0] = self.EDGE
        descriptor.contact_clamp.edges = edges
        return descriptor

    @staticmethod
    def cluster(distance: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Only the 0-2 pair enters the contact region as its distance changes."""
        radii = np.atleast_1d(distance)
        coord = np.repeat(COORD, radii.size, axis=0)
        coord[:, 1] = radii[:, None] * CONTACT_DIRECTION
        atype = np.tile([0, 2, 1, 1, 1], (radii.size, 1))
        return coord, atype

    @pytest.mark.parametrize("offset", [0.0, 0.3])
    def test_contacts_at_or_beyond_the_edge_read_unchanged(self, offset: float) -> None:
        coord, atype = self.cluster(self.EDGE + offset)
        np.testing.assert_array_equal(
            evaluate(self.build(), coord, atype),
            evaluate(DescrptDPA4C(**CONTACT_CONFIG), coord, atype),
        )

    @pytest.mark.parametrize("distance", [0.3, 0.6, 0.7])
    def test_edge_below_the_data_edge_reads_the_clamped_length(
        self, distance: float
    ) -> None:
        """The radial features see the clamped length, the harmonics the true one."""
        clamped = self.build()
        seen = clamped.contact_clamp.call(
            np.array([distance]), np.array([0]), np.array([2])
        )[0]
        assert seen > distance
        features = {}
        for name, descriptor, length in (
            ("clamped", clamped, distance),
            ("plain", DescrptDPA4C(**CONTACT_CONFIG), seen),
        ):
            coord, atype = self.cluster(length)
            graph, atype_local = build_graph(descriptor, coord, atype)
            src, dst = graph.edge_index
            (edge,) = np.flatnonzero((src == 1) & (dst == 0) & graph.edge_mask)
            np.testing.assert_allclose(graph.edge_vec[edge] / length, CONTACT_DIRECTION)
            features[name] = [
                block[edge] for block in edge_features(descriptor, graph, atype_local)
            ]
        for clamped, plain in zip(features["clamped"], features["plain"], strict=True):
            np.testing.assert_allclose(clamped, plain, rtol=1.0e-12, atol=1.0e-14)

    @pytest.mark.parametrize("n_blocks", [1, 2])
    def test_a_frozen_dimer_reads_one_separation(self, n_blocks: int) -> None:
        """Below the frozen radius a dimer descriptor no longer depends on r."""
        descriptor = randomize_attentions(self.build(n_blocks=n_blocks))
        plain = randomize_attentions(
            DescrptDPA4C(**{**CONTACT_CONFIG, "n_blocks": n_blocks})
        )
        atype = np.array([[0, 2]], dtype=np.int64)

        def dimer(model: DescrptDPA4C, distance: float) -> np.ndarray:
            coord = np.stack([np.zeros(3), distance * CONTACT_DIRECTION])[None]
            return evaluate(model, coord, atype)

        frozen = self.INNER * self.EDGE
        reference = dimer(descriptor, frozen)
        for distance in (0.15, 0.3, 0.45):
            np.testing.assert_allclose(
                dimer(descriptor, distance), reference, atol=1.0e-11, rtol=0.0
            )
        # Without the clamp the dimer reads the separation, so the contract is
        # not vacuous.
        assert np.abs(dimer(plain, 0.3) - dimer(plain, frozen)).max() > 1.0e-6

    def test_clamp_keeps_the_multi_block_descriptor_smooth(self) -> None:
        descriptor = randomize_attentions(self.build(n_blocks=2))
        # The moving atom changes other bonds as well. Compare the two
        # one-sided limits of each feature and its slope at both junctions.
        step = 1e-5
        for boundary in (self.INNER * self.EDGE, self.EDGE):
            distances = boundary + step * np.array([-2, -1, 0, 1, 2])
            left, near_left, center, near_right, right = evaluate(
                descriptor, *self.cluster(distances)
            )
            np.testing.assert_allclose(
                2 * near_left - left, center, rtol=1e-6, atol=1e-7
            )
            np.testing.assert_allclose(
                2 * near_right - right, center, rtol=1e-6, atol=1e-7
            )
            slope_left = (3 * center - 4 * near_left + left) / (2 * step)
            slope_right = (4 * near_right - 3 * center - right) / (2 * step)
            np.testing.assert_allclose(slope_left, slope_right, rtol=1e-6, atol=1e-7)

    def test_serialization_roundtrip_keeps_the_recorded_edges(self) -> None:
        coord, atype = self.cluster(0.7)
        clamped = self.build()
        data = clamped.serialize()
        assert data["@version"] == 5
        restored = DescrptDPA4C.deserialize(data)
        np.testing.assert_array_equal(
            restored.contact_clamp.edges, clamped.contact_clamp.edges
        )
        np.testing.assert_array_equal(
            evaluate(restored, coord, atype),
            evaluate(clamped, coord, atype),
        )

    def test_a_record_without_a_window_restores_the_plain_descriptor(self) -> None:
        """A record of an earlier format with an empty window reads as unbridged."""
        plain = DescrptDPA4C(**CONTACT_CONFIG)
        data = plain.serialize()
        data["@version"] = 3
        data.pop("contact_clamp")
        data.update(
            inner_clamp_f_inner=None,
            inner_clamp_f_outer=None,
            inner_clamp_scale="covalent",
        )
        restored = DescrptDPA4C.deserialize(data)
        assert restored.contact_clamp is None
        coord, atype = self.cluster(0.3)
        np.testing.assert_array_equal(
            evaluate(restored, coord, atype),
            evaluate(plain, coord, atype),
        )

    def test_a_cutoff_inside_the_largest_contact_edge_is_refused(self) -> None:
        with pytest.raises(ValueError, match="largest contact edge"):
            self.build(rcut=1.0)

    def test_clamp_is_branch_local_under_parameter_sharing(self) -> None:
        clamped = self.build()
        plain = DescrptDPA4C(**CONTACT_CONFIG)
        clamped.share_params(plain, shared_level=0)
        coord, atype = self.cluster(0.3)
        assert clamped.radial_embedding is plain.radial_embedding
        assert clamped.contact_clamp is not None
        delta = evaluate(clamped, coord, atype) - evaluate(plain, coord, atype)
        assert np.abs(delta).max() > 1e-3


def _dimer_probe(
    descriptor: DescrptDPA4C,
    distance: torch.Tensor,
    *,
    active: bool = True,
) -> torch.Tensor:
    """Contract the descriptor of one undirected dimer into a scalar."""
    zero = torch.zeros_like(distance)
    edge_vec = torch.stack(
        [
            torch.stack([distance, zero, zero]),
            torch.stack([-distance, zero, zero]),
        ]
    )
    graph = NeighborGraph(
        n_node=torch.tensor([2], dtype=torch.long, device=env.DEVICE),
        edge_index=torch.tensor(
            [[1, 0], [0, 1]],
            dtype=torch.long,
            device=env.DEVICE,
        ),
        edge_vec=edge_vec,
        edge_mask=torch.full(
            (2,),
            active,
            dtype=torch.bool,
            device=env.DEVICE,
        ),
    )
    atype = torch.zeros(2, dtype=torch.long, device=env.DEVICE)
    output = descriptor.call_graph(graph, atype).invariant
    cotangent = torch.linspace(
        -0.7,
        1.3,
        output.numel(),
        dtype=output.dtype,
        device=output.device,
    ).reshape_as(output)
    return (output * cotangent).sum()


def _dimer_derivatives(
    descriptor: DescrptDPA4C,
    distance: float,
    order: int = 3,
    *,
    active: bool = True,
) -> list[torch.Tensor]:
    """Return radial derivatives from the value through the requested order."""
    radius = torch.tensor(
        distance,
        dtype=torch.float64,
        device=env.DEVICE,
        requires_grad=True,
    )
    derivatives = [_dimer_probe(descriptor, radius, active=active)]
    for _ in range(order):
        derivatives.append(
            torch.autograd.grad(
                derivatives[-1],
                radius,
                create_graph=True,
            )[0]
        )
    return derivatives


@pytest.mark.parametrize("n_blocks", [1, 2])
def test_cutoff_is_c3_continuous(n_blocks: int) -> None:
    """Isolate one edge or the second block at each radius before comparing."""
    if n_blocks == 1:
        descriptor = reference = tensor_descriptor(channels=16, lmax=4).eval()
    else:
        descriptor = tensor_descriptor(
            channels=16, lmax=3, rcut=[3.0, 2.0], n_blocks=2
        ).eval()
        reference = tensor_descriptor(channels=16, lmax=3).eval()
    cutoff = descriptor.block_rcut[-1]

    def contribution(offset: float, order: int) -> list[torch.Tensor]:
        radius = cutoff + offset
        values = _dimer_derivatives(descriptor, radius, order)
        baseline = _dimer_derivatives(reference, radius, order, active=n_blocks == 2)
        return [x - y for x, y in zip(values, baseline, strict=True)]

    assert contribution(-0.5, 0)[0].abs() > 1e-5
    for offset in (0.0, 1e-5):
        for value in contribution(offset, 3):
            torch.testing.assert_close(
                value, torch.zeros_like(value), rtol=0, atol=1e-14
            )
    for value, tolerance in zip(
        contribution(-1e-5, 3), (1e-14, 1e-12, 2e-8, 5e-4), strict=True
    ):
        assert value.abs() < tolerance


@pytest.mark.parametrize("n_blocks", [1, 2])
def test_contact_clamp_is_c4_continuous(n_blocks: int) -> None:
    # The data edge of the dimer is 0.8 Å and the clamp freezes the
    # separation at and below 0.5 Å. The septic smootherstep that is the
    # slope of the read separation has a triple zero at both ends, so the
    # separation is C^4 at the edge, where it joins the plain descriptor,
    # and flat to the same order at the inner radius, where the probe
    # joins a constant. Probe either side close enough to distinguish
    # the limiting fourth derivative from a finite jump.
    descriptor = tensor_descriptor(
        channels=16, lmax=4, n_blocks=n_blocks, **CLAMP | {"contact_clamp": 0.625}
    )
    descriptor.contact_clamp.edges.fill_(0.8)
    descriptor.eval()
    plain = tensor_descriptor(channels=16, lmax=4, n_blocks=n_blocks).eval()
    for offset in (-1e-11, 1e-11):
        inner = _dimer_derivatives(descriptor, 0.5 + offset, order=4)
        for order, value in enumerate(inner[1:], start=1):
            torch.testing.assert_close(
                value,
                torch.zeros_like(value),
                atol=1e-6 if order == 4 else 1e-8,
                rtol=0,
            )
        outer = _dimer_derivatives(descriptor, 0.8 + offset, order=4)
        reference = _dimer_derivatives(plain, 0.8 + offset, order=4)
        assert reference[3].abs() > 1e-3
        for order, (value, target) in enumerate(zip(outer, reference, strict=True)):
            torch.testing.assert_close(
                value, target, atol=1e-6 if order == 4 else 1e-8, rtol=0
            )


def test_frozen_bond_reads_one_separation() -> None:
    descriptor = tensor_descriptor(**CLAMP | {"contact_clamp": 0.625})
    descriptor.contact_clamp.edges.fill_(0.8)
    descriptor.eval()
    plain = tensor_descriptor().eval()
    near = torch.tensor(0.2, dtype=torch.float64, device=env.DEVICE)
    far = torch.tensor(0.5, dtype=torch.float64, device=env.DEVICE)
    # The plain descriptor must see the difference, or the comparison is
    # vacuous.
    assert (_dimer_probe(plain, near) - _dimer_probe(plain, far)).abs() > 1e-3
    # The bond keeps its direction, which the regularization moves by
    # 1e-14 between the two lengths.
    torch.testing.assert_close(
        _dimer_probe(descriptor, near),
        _dimer_probe(descriptor, far),
        atol=1e-12,
        rtol=0.0,
    )


def test_coincident_edge_has_finite_third_derivative() -> None:
    descriptor = tensor_descriptor(lmax=3).eval()
    derivatives = _dimer_derivatives(descriptor, 0.0)
    for derivative in derivatives:
        assert torch.isfinite(derivative)
    # Direction regularization makes the probe even in the separation, so
    # every odd radial derivative vanishes at coincidence.
    for order in (1, 3):
        torch.testing.assert_close(
            derivatives[order],
            torch.zeros_like(derivatives[order]),
            atol=1e-12,
            rtol=0.0,
        )
