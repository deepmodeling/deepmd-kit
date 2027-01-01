# SPDX-License-Identifier: LGPL-3.0-or-later
"""Contact clamp profiles, records and edges of a bridged model."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)
from deepmd.dpmodel.neighbor.contact_clamp import (
    CONTACT_RESOLUTION,
    PADDING_EDGE,
    ContactClamp,
)

from ...support.devices import (
    DEVICES,
)

if TYPE_CHECKING:
    from deepmd.execution.neighbor.contact_clamp import ContactClamp as TorchClamp

TYPE_MAP = ["O", "H", "Si"]


def _edge(clamp: ContactClamp, center: int, neighbor: int) -> float:
    return float(np.asarray(clamp.edges)[center, neighbor])


def _read(
    clamp: ContactClamp, distance: np.ndarray, center: int, neighbor: int
) -> np.ndarray:
    types = np.full(distance.shape[0], center, dtype=np.int64)
    return np.asarray(
        clamp.call(distance, types, np.full_like(types, neighbor))
    ).reshape(-1)


def test_clamped_geometry_separates_read_radius_from_direction() -> None:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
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
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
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
    edges = np.asarray(clamp.edges)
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


def _observe(
    clamp: ContactClamp,
    distance: list[float] | np.ndarray,
    center: list[int] | np.ndarray,
    neighbor: list[int] | np.ndarray,
    frame: list[int] | np.ndarray,
    mask: list[bool] | np.ndarray | None = None,
) -> None:
    distance = np.asarray(distance, dtype=np.float64)
    if mask is None:
        mask = np.ones(distance.shape[0], dtype=bool)
    clamp.observe(
        distance,
        np.asarray(center),
        np.asarray(neighbor),
        np.asarray(mask),
        np.asarray(frame),
    )


def test_one_frame_support_is_a_running_minimum_that_ignores_padding() -> None:
    clamp = ContactClamp(TYPE_MAP, support=1)
    start = np.asarray(clamp.edges).copy()
    oh = 0.4 * _edge(clamp, 0, 1)
    # Only the first contact is real, unmasked and below its covalent distance.
    _observe(
        clamp,
        [oh, 0.2, 5.0, 0.1],
        [0, 1, 2, -1],
        [1, 1, 2, 0],
        [0, 0, 0, 0],
        mask=[True, False, True, True],
    )
    edges = np.asarray(clamp.edges)
    assert edges[0, 1] == oh and edges[1, 0] == oh
    assert edges[1, 1] == start[1, 1]
    assert edges[2, 2] == start[2, 2]
    np.testing.assert_array_equal(edges[3, :], start[3, :])
    np.testing.assert_array_equal(edges[:, 3], start[:, 3])
    # A longer contact of a later batch changes nothing.
    _observe(clamp, [2 * oh], [1], [0], [0])
    assert _edge(clamp, 0, 1) == oh


def test_contact_support_uses_distinct_distance_bins() -> None:
    """Each frame contributes the shortest contact for each element pair."""
    clamp = ContactClamp(TYPE_MAP, support=3)
    start = _edge(clamp, 0, 1)
    _observe(clamp, [0.50, 0.58], [0, 0], [1, 1], [0, 0])
    assert _edge(clamp, 0, 1) == start
    _observe(clamp, [0.70, 0.60], [0, 1], [1, 0], [0, 1])
    assert _edge(clamp, 0, 1) == 0.70 == _edge(clamp, 1, 0)
    _observe(clamp, [0.55], [0], [1], [0])
    assert _edge(clamp, 0, 1) == 0.60
    np.testing.assert_array_equal(np.asarray(clamp.contacts)[0, 1], [0.50, 0.55, 0.60])


def test_the_clamp_is_the_identity_at_and_above_every_edge() -> None:
    rng = np.random.default_rng(3)
    for support in (1, 3):
        clamp = ContactClamp(TYPE_MAP, support=support)
        distance = rng.uniform(0.3, 3.0, 64)
        center = rng.integers(0, 3, 64)
        neighbor = rng.integers(0, 3, 64)
        _observe(clamp, distance, center, neighbor, np.arange(64))
        read = np.asarray(clamp.call(distance, center, neighbor))
        edge = np.asarray(clamp.edges)[center, neighbor]
        above = distance >= edge
        np.testing.assert_array_equal(read[above], distance[above])
        if support == 1:
            assert above.all()


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_observe_edges_reads_types_and_frames_from_the_graph(backend: str) -> None:
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from deepmd.execution.neighbor.contact_clamp import ContactClamp as TorchClamp

        clamp = TorchClamp(TYPE_MAP, support=2).to("cpu")
        array = torch.from_numpy
    else:
        clamp = ContactClamp(TYPE_MAP, support=2)
        array = np.asarray
    # Sparse frame identifiers remain distinct even when a flat
    # frame-times-pair-count index would overflow int64.
    first, second = -(2**63), 2**62
    edge_vec = np.array(
        [[0.3, 0.0, 0.0], [0.0, 0.35, 0.0], [0.4, 0.0, 0.0], [0.4, 0, 0]]
    )
    edge_index = np.array([[0, 2, 3, 4], [1, 0, 4, 3]])
    atype = np.array([0, 2, 2, 0, 2])
    graph = (
        array(edge_vec),
        array(edge_index),
        array(atype),
        array(np.ones(4, dtype=bool)),
        array(np.array([first, first, first, second, second])),
    )
    with pytest.raises(ValueError, match="nonnegative frame count"):
        clamp.observe_edges(*graph, nframes=-1)
    with pytest.raises(ValueError, match="active center frames"):
        clamp.observe_edges(*graph, nframes=2)
    clamp.observe_edges(*graph)
    np.testing.assert_array_equal(clamp.contacts[0, 2], [0.3, 0.4])
    assert _edge(clamp, 0, 2) == pytest.approx(0.4)
    assert _edge(clamp, 2, 0) == pytest.approx(0.4)


def test_merged_records_keep_independent_slots_in_either_rank_order() -> None:
    """A duplicate on another rank cannot cancel a restored independent slot."""
    clamp = ContactClamp(TYPE_MAP, support=3)
    a, b = 0.50000575, 0.500006
    records = np.stack([clamp.contacts, clamp.contacts])
    records[0, 0, 0] = [a, b, 0.8]
    records[1, 0, 0] = [b, 0.8, 0.9]
    for order in (records, records[::-1]):
        np.testing.assert_array_equal(clamp.merged(order)[0, 0], [a, b, 0.8])


def test_merged_records_equal_one_record_of_all_batches() -> None:
    rng = np.random.default_rng(5)
    batches = [
        (rng.uniform(0.3, 2.0, 40), rng.integers(0, 3, 40), rng.integers(0, 3, 40))
        for _ in range(3)
    ]
    whole = ContactClamp(TYPE_MAP, support=3)
    ranks = [ContactClamp(TYPE_MAP, support=3) for _ in batches]
    for index, (distance, center, neighbor) in enumerate(batches):
        frame = index * 100 + rng.integers(0, 10, 40)
        # Each rank contributes a distinct distance in the same bin.
        distance[0] = 0.25 + index * CONTACT_RESOLUTION / 4
        center[0], neighbor[0] = 0, 1
        _observe(whole, distance, center, neighbor, frame)
        _observe(ranks[index], distance, center, neighbor, frame)
    records = np.stack([np.asarray(rank.contacts) for rank in ranks])
    for order in (records, records[::-1]):
        merged = ContactClamp(TYPE_MAP, support=3).merged(order)
        np.testing.assert_array_equal(merged, whole.contacts)


def test_replaying_a_contact_leaves_the_record_unchanged() -> None:
    # The first two contacts occupy the same bin. The third starts the next bin.
    contacts = [0.5 + 3e-7, 0.5 + 9e-7, 0.5 + 1.5e-6, 0.6]
    clamp = ContactClamp(TYPE_MAP, support=3)
    for frame, separation in enumerate(contacts):
        _observe(clamp, [separation], [0], [1], [frame])
    record = np.array(clamp.contacts, copy=True)
    edge = _edge(clamp, 0, 1)
    assert edge == contacts[3]
    # Equal bins count once across batches, including the reverse pair.
    for separation in (*contacts, contacts[0] + 1e-9):
        _observe(clamp, [separation], [1], [0], [0])
        np.testing.assert_array_equal(np.asarray(clamp.contacts), record)
        assert _edge(clamp, 0, 1) == edge


def test_the_record_does_not_depend_on_the_order_or_split_of_the_contacts() -> None:
    values = np.concatenate([0.5 + 5e-7 * np.arange(8), [0.7, 0.9]])
    zeros = np.zeros(10, dtype=np.int64)
    whole = ContactClamp(TYPE_MAP, support=3)
    _observe(whole, values, zeros, zeros + 1, np.arange(10))
    for seed in range(4):
        order = np.random.default_rng(seed).permutation(10)
        split = ContactClamp(TYPE_MAP, support=3)
        for chunk in np.array_split(order, 3):
            _observe(split, values[chunk], zeros[chunk], zeros[chunk] + 1, chunk)
        np.testing.assert_array_equal(
            np.asarray(split.contacts), np.asarray(whole.contacts)
        )


def test_serialize_roundtrip_keeps_the_record_and_the_edges() -> None:
    clamp = ContactClamp(TYPE_MAP, inner=0.7, support=2)
    _observe(clamp, [0.5, 0.6], [0, 0], [1, 1], [0, 1])
    restored = ContactClamp.deserialize(clamp.serialize())
    assert restored.inner == 0.7
    assert restored.support == 2
    assert restored.type_map == TYPE_MAP
    np.testing.assert_array_equal(np.asarray(restored.edges), np.asarray(clamp.edges))
    np.testing.assert_array_equal(
        np.asarray(restored.contacts), np.asarray(clamp.contacts)
    )


@pytest.mark.parametrize(
    ("name", "invalid"),
    [("edges", [np.nan, np.inf, 0.0, -0.1]), ("contacts", [np.nan, -np.inf, -0.1])],
)
def test_invalid_recorded_distances(name: str, invalid: list[float]) -> None:
    record = ContactClamp(TYPE_MAP).serialize()
    for value in invalid:
        record["@variables"][name][0, 2] = value
        with pytest.raises(ValueError, match=rf"contact_clamp\.{name}"):
            ContactClamp.deserialize(record)


@pytest.mark.parametrize("support", [0, -1, True, 2.5])
def test_support_must_be_a_positive_integer(support: float) -> None:
    with pytest.raises(ValueError, match="support"):
        ContactClamp(TYPE_MAP, support=support)


def _require_cuda_record(name: str) -> None:
    import torch

    from deepmd.execution.runtime.cxx_op import (
        has_op,
    )
    from deepmd.execution.runtime.device import (
        is_nvidia,
    )

    if not torch.cuda.is_available() or not is_nvidia("cuda"):
        pytest.skip("NVIDIA CUDA is unavailable")
    if not has_op(name, "cuda", allow_composite=False):
        pytest.skip(f"The CUDA kernel for {name} is unavailable")


class TestTorchClamp:
    """The contact clamp updates its Torch buffers in place."""

    @pytest.fixture(autouse=True)
    def _require_torch(self) -> None:
        pytest.importorskip("torch")

    @staticmethod
    def _clamp(support: int = 3) -> TorchClamp:
        from deepmd.execution.neighbor.contact_clamp import (
            ContactClamp as ContactClampPT,
        )

        return ContactClampPT(TYPE_MAP, inner=0.75, support=support).to("cpu")

    def test_matches_the_dpmodel_clamp(self) -> None:
        import torch

        reference = ContactClamp(TYPE_MAP, inner=0.75, support=3)
        _observe(reference, [0.2, 0.3, 0.5], [0] * 3, [1] * 3, [0, 1, 2])
        clamp = self._clamp()
        clamp.adopt(torch.from_numpy(reference.contacts))
        rng = np.random.default_rng(1)
        distance = rng.uniform(0.0, 3.0, (32, 1))
        center = rng.integers(-1, 3, 32)
        neighbor = rng.integers(0, 3, 32)
        expected = np.asarray(reference.call(distance, center, neighbor))
        for mode in (True, False):
            clamp.train(mode)
            actual = clamp.call(
                torch.from_numpy(distance),
                torch.from_numpy(center),
                torch.from_numpy(neighbor),
            )
            np.testing.assert_array_equal(actual.numpy(), expected)
            np.testing.assert_array_equal(clamp.contacts.numpy(), reference.contacts)

    def test_observe_matches_the_dpmodel_record_and_updates_buffers_in_place(
        self,
    ) -> None:
        import torch

        rng = np.random.default_rng(2)
        distance = rng.uniform(0.3, 2.0, 50)
        center = rng.integers(-1, 3, 50)
        neighbor = rng.integers(0, 3, 50)
        mask = rng.uniform(size=50) > 0.2
        frame = rng.integers(0, 6, 50)
        reference = ContactClamp(TYPE_MAP, support=3)
        reference.observe(distance, center, neighbor, mask, frame)
        clamp = self._clamp()
        buffers = dict(clamp.named_buffers())
        assert {"edges", "contacts"} <= set(buffers)
        clamp.observe(
            *(torch.from_numpy(a) for a in (distance, center, neighbor, mask, frame))
        )
        assert clamp.edges is buffers["edges"]
        assert clamp.contacts is buffers["contacts"]
        np.testing.assert_array_equal(clamp.contacts.numpy(), reference.contacts)
        np.testing.assert_array_equal(clamp.edges.numpy(), reference.edges)

    @pytest.mark.parametrize("device", DEVICES)
    def test_contact_bin_boundary_and_restored_slots(self, device: str) -> None:
        """A represented boundary gives equal bins but cannot erase a restored slot."""
        import torch

        if device == "cuda":
            _require_cuda_record("contact_record")
        distances = np.array([0.50000575, 0.500006])
        reference = ContactClamp(TYPE_MAP, support=2)
        _observe(reference, distances, [0, 0], [0, 0], [0, 1])
        # Both binary64 values multiplied by 1e6 fall below 500006.
        np.testing.assert_array_equal(reference.contacts[0, 0], [distances[0], np.inf])
        clamp = self._clamp(2).to(device)
        values = torch.from_numpy(distances).to(device)
        types = torch.zeros_like(values, dtype=torch.long)
        batch = values, types, types, values > 0, torch.arange(2, device=device)
        clamp.observe(*batch)
        np.testing.assert_array_equal(clamp.contacts.cpu().numpy(), reference.contacts)
        assert clamp.edges[0, 0] == clamp.start[0, 0]

        state = self._clamp(2).state_dict()
        state["contacts"][0, 0] = torch.from_numpy(distances)
        state["edges"][0, 0] = distances[1]
        clamp.load_state_dict(state)
        clamp.observe(*batch)
        merged = clamp.merged(torch.stack([clamp.contacts, clamp.contacts]))
        torch.testing.assert_close(merged[0, 0], values, rtol=0, atol=0)
        assert clamp.edges[0, 0] == distances[1]

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("graph", [False, True])
    def test_smaller_contact_displaces_independent_saved_slots(
        self, device: str, graph: bool
    ) -> None:
        """A batch bin competes only with the first saved slot in its bin."""
        import torch

        if device == "cuda":
            _require_cuda_record("contact_record.graph" if graph else "contact_record")
        clamp = self._clamp(3).to(device)
        state = self._clamp(3).state_dict()
        state["contacts"][0, 0, :2] = torch.tensor(
            [0.50000575, 0.500006], dtype=torch.float64
        )
        for distances in (
            [0.4],
            [0.4, 0.40000025, 0.5000055],
            [0.5000055, 0.40000025, 0.4],
        ):
            clamp.load_state_dict(state)
            values = clamp.contacts.new_tensor(distances)
            types = torch.zeros_like(values, dtype=torch.long)
            frame = torch.arange(len(values), device=device)
            if graph:
                vec = torch.stack([values, types, types], dim=1)
                clamp.observe_edges(
                    vec,
                    torch.stack([frame, frame]),
                    types,
                    values > 0,
                    frame,
                )
            else:
                clamp.observe(values, types, types, values > 0, frame)
            expected = [0.4, 0.50000575 if len(values) == 1 else 0.5000055, 0.500006]
            assert clamp.contacts[0, 0].tolist() == expected
            assert clamp.edges[0, 0] == expected[-1]
            merged = clamp.merged(torch.stack([clamp.contacts, clamp.contacts]))
            torch.testing.assert_close(merged, clamp.contacts, rtol=0, atol=0)

    @pytest.mark.cuda_ci
    @pytest.mark.parametrize("support", [1, 3, 8])
    def test_cuda_distinct_frame_minima(self, support: int) -> None:
        """Repeated frames, reversed pairs and bin boundaries agree exactly."""
        import torch

        _require_cuda_record("contact_record")
        clamp = self._clamp(support).cuda()
        rng = np.random.default_rng(2)
        for size in (0, 4097, 512):
            distance = np.arange(size, dtype=np.float64) * CONTACT_RESOLUTION
            values = (
                distance,
                rng.integers(-1, 4, size),
                rng.integers(-1, 4, size),
                rng.uniform(size=size) > 0.2,
                rng.integers(0, 64, size),
            )
            batch = [torch.as_tensor(a, device="cuda") for a in values]
            reference = clamp.observed(*batch)
            ops = torch.ops.deepmd
            with patch.object(
                ops, "contact_record", wraps=ops.contact_record
            ) as record:
                clamp.observe(*batch)
            if size:
                record.assert_called_once()
            torch.testing.assert_close(clamp.contacts, reference, rtol=0, atol=0)
            torch.testing.assert_close(
                clamp.edges, clamp.edges_of(reference), rtol=0, atol=0
            )

    @pytest.mark.cuda_ci
    @pytest.mark.parametrize("precision", ["float32", "float64"])
    def test_cuda_graph_contacts(self, precision: str) -> None:
        """Graph gathers and norm rounding preserve the recorded bins."""
        import torch

        _require_cuda_record("contact_record.graph")
        clamp = self._clamp().cuda()
        rng = np.random.default_rng(23)
        # The two possible reduction orders for this row round the norm
        # into adjacent distance bins. A single frame exposes either result.
        point = (
            [0.1287679672241211, 0.21756215393543243, 0.26265716552734375]
            if precision == "float32"
            else [0.2514513171672496, 0.13216644308515613, 0.22848967350423832]
        )
        v = torch.tensor([point], dtype=getattr(torch, precision), device="cuda")
        zero = torch.zeros(1, dtype=torch.long, device="cuda")
        clamp.observe_edges(v, zero.expand(2, 1), zero, zero == 0, zero)
        torch.testing.assert_close(
            clamp.contacts[0, 0, 0], (v * v).sum(-1).sqrt()[0].double(), atol=0, rtol=0
        )
        reference = ContactClamp(TYPE_MAP, support=3)
        reference.observe_edges(
            v.cpu().numpy(),
            np.zeros((2, 1), dtype=np.int64),
            np.array([0]),
            np.array([True]),
            np.array([0]),
        )
        np.testing.assert_array_equal(clamp.contacts.cpu().numpy(), reference.contacts)
        types = torch.as_tensor(rng.integers(-1, 4, 256), device="cuda")
        frame = torch.arange(256, device="cuda") // 4
        for n in (0, 4097, 512):
            vec = rng.uniform(-0.5, 0.5, (n, 3)).astype(precision)
            vec[::2, 1:] = 0
            vec[::2, 0] = np.arange(len(vec[::2])) * CONTACT_RESOLUTION
            v = torch.as_tensor(vec, device="cuda")
            index = torch.as_tensor(rng.integers(0, 256, (n, 2)), device="cuda").T
            mask = torch.as_tensor(rng.uniform(size=n) > 0.2, device="cuda")
            src, dst = index
            expected = clamp.observed(
                (v * v).sum(-1).sqrt(), types[dst], types[src], mask, frame[dst]
            )
            record = torch.ops.deepmd.contact_record
            with patch.object(record, "graph", wraps=record.graph) as graph:
                clamp.observe_edges(v, index, types, mask, frame, nframes=64)
            if n:
                graph.assert_called_once()
            torch.testing.assert_close(clamp.contacts, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                clamp.edges, clamp.edges_of(expected), atol=0, rtol=0
            )

    def test_state_without_a_clamp_keeps_the_empty_record(self) -> None:
        clamp = self._clamp()
        start = clamp.edges.clone()
        clamp.load_state_dict({}, strict=True)
        np.testing.assert_array_equal(clamp.edges.numpy(), start.numpy())
        assert np.isinf(clamp.contacts.numpy()).all()
        for field in ("edges", "contacts"):
            partial = clamp.state_dict()
            del partial[field]
            with pytest.raises(ValueError, match=f"missing .*{field}"):
                clamp.load_state_dict(partial)

    def test_checkpoints_validate_distances_before_resizing(self) -> None:
        source = self._clamp()
        source.contacts[0, 0, 0] = 0.0
        for support in (source.support, 1):
            target = self._clamp(support)
            target.load_state_dict(source.state_dict())
            assert target.contacts[0, 0, 0] == 0.0
            for name in ("edges", "contacts"):
                state = source.state_dict()
                state[name] = state[name].clone()
                state[name].view(-1)[-1] = np.nan
                with pytest.raises(ValueError, match=rf"contact_clamp\.{name}"):
                    target.load_state_dict(state)

    @pytest.mark.parametrize(("written", "read"), [(3, 1), (1, 3), (2, 5)])
    def test_state_of_another_support_keeps_its_smallest_contacts(
        self, written: int, read: int
    ) -> None:
        rng = np.random.default_rng(4)
        arrays = (
            rng.uniform(0.3, 1.0, 40),
            rng.integers(0, 3, 40),
            rng.integers(0, 3, 40),
            np.ones(40, dtype=bool),
            np.arange(40),
        )
        import torch

        source = self._clamp(written)
        source.observe(*(torch.from_numpy(a) for a in arrays))
        target = self._clamp(read)
        target.load_state_dict(source.state_dict(), strict=True)
        reference = ContactClamp(TYPE_MAP, support=read)
        reference.observe(*arrays)
        kept = min(written, read)
        np.testing.assert_array_equal(
            target.contacts.numpy()[..., :kept], reference.contacts[..., :kept]
        )
        assert np.isinf(target.contacts.numpy()[..., kept:]).all()
        expected = source.start.numpy()
        if read < written:
            expected = np.minimum(expected, source.contacts.numpy()[..., read - 1])
        np.testing.assert_array_equal(target.edges.numpy(), expected)

    def test_synchronization_without_a_process_group_is_a_no_op(self) -> None:
        import torch

        from deepmd.train.update.distributed import (
            synchronize_contact_edges,
        )

        clamp = self._clamp(support=1)
        start = clamp.edges.clone()
        index = torch.zeros(1, dtype=torch.int64)
        distance = torch.tensor([0.5], dtype=torch.float64)
        clamp.observe(distance, index, index, index == 0, index)
        contacts, edges = clamp.contacts.clone(), clamp.edges.clone()
        assert contacts[0, 0, 0] == edges[0, 0] == 0.5 < start[0, 0]
        synchronize_contact_edges([clamp])
        torch.testing.assert_close(clamp.contacts, contacts, rtol=0, atol=0)
        torch.testing.assert_close(clamp.edges, edges, rtol=0, atol=0)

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
