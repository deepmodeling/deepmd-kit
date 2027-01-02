# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import numpy as np
import pytest

from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    CONTACT_RESOLUTION,
    PADDING_EDGE,
    ContactClamp,
)
from tests.python.geometry.environment.contacts import (
    TYPE_MAP,
    _edge,
    _observe,
)


def _read(
    clamp: ContactClamp, distance: np.ndarray, center: int, neighbor: int
) -> np.ndarray:
    types = np.full(distance.shape[0], center, dtype=np.int64)
    return np.asarray(
        clamp.call(distance, types, np.full_like(types, neighbor))
    ).reshape(-1)


def test_clamped_geometry_separates_read_radius_from_direction() -> None:
    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        clamped_edge_geometry,
    )

    clamp = ContactClamp(["O"], inner=0.75)
    vec = np.zeros((4, 3))
    vec[:, 0] = [0.0, 0.1, 0.2, 2.0]
    types = np.zeros(4, dtype=np.int64)
    mapped, radius = clamped_edge_geometry(
        vec, lambda r: clamp.read_with_identity_mask(r, types, types), eps=0.1
    )
    np.testing.assert_array_equal(mapped[0], np.zeros(3))
    np.testing.assert_array_equal(mapped[1], mapped[2])
    np.testing.assert_array_equal(radius[:3], np.full((3, 1), radius[1, 0]))
    np.testing.assert_allclose(radius[1, 0], np.hypot(mapped[1, 0], 0.1))
    np.testing.assert_array_equal(mapped[-1], vec[-1])


def test_geometry_keeps_the_clamp_derivatives_near_the_data_edge() -> None:
    """Inside the ramp the scalar clamp sets the derivatives even at FP32 resolution."""
    torch = pytest.importorskip("torch")
    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        clamped_edge_geometry,
    )

    clamp = ContactClamp(["O"])
    edge = _edge(clamp, 0, 0)
    r = torch.linspace(
        0.98 * edge,
        0.999 * edge,
        256,
        dtype=torch.float32,
        device="cpu",
        requires_grad=True,
    )
    types = torch.zeros_like(r, dtype=torch.long)
    vec = torch.stack((r, torch.zeros_like(r), torch.zeros_like(r)), dim=1)
    eps = 0.1
    mapped, radius = clamped_edge_geometry(
        vec, lambda length: clamp.read_with_identity_mask(length, types, types), eps
    )
    read = clamp.call(r, types, types)
    for actual, expected in (
        (mapped[:, 0], read),
        (radius[:, 0], (read.square() + eps**2).sqrt()),
    ):
        for _ in range(2):
            actual = torch.autograd.grad(actual.sum(), r, create_graph=True)[0]
            expected = torch.autograd.grad(expected.sum(), r, create_graph=True)[0]
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_initial_edges_are_the_covalent_bond_lengths() -> None:
    clamp = ContactClamp(TYPE_MAP)
    radius = covalent_radii_from_type_map(TYPE_MAP)
    edges = clamp.edges.cpu().numpy()
    assert edges.shape == (4, 4)
    np.testing.assert_allclose(edges[:3, :3], radius[:, None] + radius[None, :])
    np.testing.assert_array_equal(edges[3, :], PADDING_EDGE)
    np.testing.assert_array_equal(edges[:, 3], PADDING_EDGE)


@pytest.mark.parametrize("inner", [0.0, 1.0, -0.5, 1.5])
def test_inner_fraction_must_lie_in_the_open_unit_interval(inner: float) -> None:
    with pytest.raises(ValueError, match="strictly between"):
        ContactClamp(TYPE_MAP, inner=inner)


def test_profile_is_identity_above_and_frozen_below() -> None:
    clamp = ContactClamp(TYPE_MAP, inner=0.75)
    edge = _edge(clamp, 0, 1)
    above = edge * np.array([1.0, 1.01, 1.5, 3.0])
    np.testing.assert_array_equal(_read(clamp, above, 0, 1), above)
    below = edge * np.array([0.0, 0.1, 0.5, 0.75])
    np.testing.assert_allclose(
        _read(clamp, below, 0, 1), 0.5 * (1.0 + 0.75) * edge, rtol=0.0, atol=1e-15
    )


def test_profile_is_non_decreasing_and_never_steeper_than_the_identity() -> None:
    clamp = ContactClamp(TYPE_MAP, inner=0.6)
    edge = _edge(clamp, 2, 2)
    distance = np.linspace(0.0, 1.5 * edge, 4001)
    read = _read(clamp, distance, 2, 2)
    slope = np.diff(read) / np.diff(distance)
    assert slope.min() >= 0.0
    assert slope.max() <= 1.0 + 1e-12
    # Below the edge the learned part reads a longer separation than the true
    # one; at and above it, the true one.
    assert np.all(read[distance < edge] >= distance[distance < edge])
    np.testing.assert_array_equal(read[distance >= edge], distance[distance >= edge])


def test_profile_is_c4_at_both_ends_of_the_ramp() -> None:
    """Four derivatives of the read separation match across the edge and the freeze."""
    torch = pytest.importorskip("torch")
    clamp = ContactClamp(TYPE_MAP, inner=0.7)
    edge = _edge(clamp, 0, 0)

    def derivatives(r: float) -> list[float]:
        x = torch.tensor([r], dtype=torch.float64, device="cpu", requires_grad=True)
        types = torch.zeros(1, dtype=torch.int64, device="cpu")
        values = [clamp.call(x, types, types).sum()]
        for _ in range(4):
            values.append(
                torch.autograd.grad(values[-1], x, create_graph=True)[0].sum()
            )
        return [float(v.detach()) for v in values]

    # The n-th derivative of the ramp scales as width ** (1 - n), and its
    # fourth derivative leaves either joint linearly, so the two sides are
    # probed 1e-12 apart to resolve the continuity of every order.
    width = 0.3 * edge
    for point, outside in ((edge, [edge, 1.0, 0.0, 0.0, 0.0]), (0.7 * edge, None)):
        left = derivatives(point * (1.0 - 1e-12))
        right = derivatives(point * (1.0 + 1e-12))
        for order in range(5):
            tolerance = 1e-6 * width ** (1 - order)
            assert abs(left[order] - right[order]) <= tolerance, (point, order)
        if outside is not None:
            np.testing.assert_allclose(right, outside, atol=1e-6)
    frozen = derivatives(0.5 * edge)
    np.testing.assert_allclose(frozen[1:], 0.0, atol=0.0)


def test_the_clamp_is_the_identity_at_and_above_every_edge() -> None:
    rng = np.random.default_rng(3)
    for support in (1, 3):
        clamp = ContactClamp(TYPE_MAP, support=support)
        distance = rng.uniform(0.3, 3.0, 64)
        center = rng.integers(0, 3, 64)
        neighbor = rng.integers(0, 3, 64)
        _observe(clamp, distance, center, neighbor, np.arange(64))
        read = np.asarray(clamp.call(distance, center, neighbor))
        edge = clamp.edges.cpu().numpy()[center, neighbor]
        above = distance >= edge
        np.testing.assert_array_equal(read[above], distance[above])
        if support == 1:
            assert above.all()


class TestTorchClamp:
    """The contact clamp updates its Torch buffers in place."""

    @staticmethod
    def _clamp(support: int = 3) -> ContactClamp:
        return ContactClamp(TYPE_MAP, inner=0.75, support=support).to("cpu")

    def test_a_coincident_contact_keeps_the_read_gradient_finite(self) -> None:
        import torch

        clamp = self._clamp(support=1)
        types = torch.zeros(1, dtype=torch.int64, device="cpu")
        clamp.observe(
            torch.zeros(1, dtype=torch.float64, device="cpu"),
            types,
            types,
            torch.ones(1, dtype=torch.bool, device="cpu"),
            torch.zeros(1, dtype=torch.int64, device="cpu"),
        )
        assert clamp.edges[0, 0] == CONTACT_RESOLUTION
        distance = torch.tensor(
            [0.0, 0.875 * CONTACT_RESOLUTION],
            dtype=torch.float64,
            requires_grad=True,
            device="cpu",
        )
        clamp.call(distance, types.expand(2), types.expand(2)).sum().backward()
        torch.testing.assert_close(distance.grad, distance.new_tensor([0.0, 0.5]))
