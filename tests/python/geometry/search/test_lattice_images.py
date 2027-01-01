# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full and bounded neighborhoods, periodic images and explicit candidate rows."""

import itertools
import unittest

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
    from_dense_quartet,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    GraphLayout,
    append_isolated_frames,
    apply_pair_exclusion,
    compact_nodes,
)
from deepmd.dpmodel.neighbor.local.selection import (
    mixed_slots,
    rank_candidate_rows,
    ranked_graph_view,
    type_slots,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.geometry.statistics import (
    NeighborStatOP,
)
from deepmd.execution.search.ase import (
    build_neighbor_graph_ase,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
    extend_input_and_build_neighbor_list,
)
from tests.support.execution.edges import (
    edge_multiset,
)


def _lattice_edges(
    coord: np.ndarray, box: np.ndarray | None, rcut: float
) -> list[tuple[int, int, tuple[float, ...]]]:
    """Enumerate every directed image in the orthorhombic sample cells."""
    edges = []
    for frame, points in enumerate(coord):
        offset = frame * len(points)
        cell = np.eye(3) if box is None else box[frame]
        radius = 0 if box is None else int(np.ceil(rcut / np.diag(cell).min()))
        for shift in itertools.product(range(-radius, radius + 1), repeat=3):
            images = points + shift @ cell
            vectors = images[:, None, :] - points[None, :, :]
            within = np.linalg.norm(vectors, axis=-1) <= rcut
            if not any(shift):
                np.fill_diagonal(within, False)
            for src, dst in zip(*np.nonzero(within), strict=True):
                vector = tuple(np.round(vectors[src, dst], 6))
                edges.append((offset + src, offset + dst, vector))
    return sorted(edges)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("frames", [1, 2])
def test_all_image_edges(periodic: bool, frames: int) -> None:
    # At y = 2.3 Å the periodic image is 3.7 Å from the origin.
    coord = np.array(
        [
            [[0, 0, 0], [1, 0, 0], [0, 2.3, 0], [3.5, 0, 0]],
            [[0, 0, 0], [2, 0, 0], [0, 1, 0], [1.5, 1.5, 0]],
        ]
    )[:frames]
    atype = np.tile([0, 1, 0, 1], (frames, 1))
    box = (
        np.array([np.eye(3) * length for length in (6, 7.5)[:frames]])
        if periodic
        else None
    )
    graph = build_neighbor_graph(coord, atype, box, 4.0)
    np.testing.assert_array_equal(graph.n_node, [4] * frames)
    assert edge_multiset(graph, decimals=6) == _lattice_edges(coord, box, 4.0)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_candidate_ties_across_the_limit(backend: str) -> None:
    """Tie resolution preserves the selected owners across matrix widths."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    counts = xp.asarray([5, 0, 3])
    distance = xp.asarray([1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 2.0, 1.0])
    owners = xp.asarray([3, 2, 4, 1, 0, 3, 0, 1])
    for width in (5, 512):
        ids, slots = rank_candidate_rows(
            distance, counts, 3, 1.0, width=width, owners=owners
        )
        np.testing.assert_array_equal(ids, [2, 4, 3, 7, 5])
        np.testing.assert_array_equal(slots, [0, 1, 2, 0, 1])


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_bounded_self_images_with_left_handed_cell(backend: str) -> None:
    """Exchanging two lattice vectors preserves all four in-plane self images."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    coord = xp.zeros((1, 1, 3), dtype=xp.float64)
    atype = xp.zeros((1, 1), dtype=xp.int64)
    cell = np.diag([5.0, 5.0, 12.0])
    expected = [(-5, 0, 0), (0, -5, 0), (0, 5, 0), (5, 0, 0)]
    for box in (cell, cell[[1, 0, 2]]):
        graph = build_bounded_graph(
            coord, atype, xp.asarray(box[None]), 6.0, 30, edge_dtype=coord.dtype
        )
        vectors = np.asarray(graph.edge_vec[graph.edge_mask])
        assert sorted(map(tuple, vectors)) == expected


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_bounded_image_tie_in_skew_cell(backend: str) -> None:
    """Wrapping the body center preserves an exact tie at the mixed limit."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    cell = np.array([[2.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.5, 0.5, 3.0]])
    types = xp.zeros((1, 2), dtype=xp.int64)
    # Two self images precede four equidistant images of atom 1. Among
    # the latter, shift (0, -1, 0) precedes (0, 0, -1) in the first shell.
    for dy in (0.0, -(2.0**-20), 2.0**-20):
        source = cell.sum(axis=0) / 2 + [0.0, dy, 0.0]
        coord = xp.asarray(np.stack((np.zeros(3), source))[None])
        graph = build_bounded_graph(
            coord, types, xp.asarray(cell[None]), 2.25, 3, edge_dtype=None
        )
        expected = source - cell[2 if dy < 0 else 1]
        np.testing.assert_array_equal(graph.edge_index[:, 2], [1, 0])
        np.testing.assert_array_equal(graph.edge_vec[2], expected)
        np.testing.assert_array_equal(graph.selection.sources[2], expected)


class TestNeighborGraphBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.rcut = 4.0
        self.coord = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.3, 0.0], [3.5, 0.0, 0.0]],
            dtype=np.float64,
        ).reshape(1, 4, 3)
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)

    def test_canonicalization_is_explicit(self) -> None:
        generic = build_neighbor_graph(self.coord, self.atype, None, self.rcut)
        with_csr = build_neighbor_graph(
            self.coord,
            self.atype,
            None,
            self.rcut,
            with_csr=True,
        )
        canonical = build_neighbor_graph(
            self.coord,
            self.atype,
            None,
            self.rcut,
            canonicalize=True,
        )

        self.assertFalse(generic.destination_sorted)
        self.assertIsNone(generic.destination_order)
        self.assertIsNone(generic.destination_row_ptr)
        self.assertIsNone(generic.source_order)
        self.assertIsNone(generic.source_row_ptr)
        self.assertFalse(with_csr.destination_sorted)
        self.assertIsNotNone(with_csr.destination_order)
        self.assertIsNotNone(with_csr.destination_row_ptr)
        self.assertIsNotNone(with_csr.source_order)
        self.assertIsNotNone(with_csr.source_row_ptr)
        self.assertTrue(canonical.destination_sorted)
        np.testing.assert_array_equal(
            canonical.destination_order,
            np.arange(canonical.edge_index.shape[1]),
        )
        real_destination = canonical.edge_index[1, canonical.edge_mask]
        self.assertTrue(bool(np.all(real_destination[:-1] <= real_destination[1:])))
        self.assertEqual(
            edge_multiset(canonical, decimals=6), edge_multiset(generic, decimals=6)
        )

    def test_neighbor_only_across_periodic_boundary(self) -> None:
        """Only the 1 Å periodic image is in range. The direct distance is 5 Å."""
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        coord = np.array([[0.5, 0.0, 0.0], [5.5, 0.0, 0.0]], dtype=np.float64).reshape(
            1, 2, 3
        )
        atype = np.array([[0, 0]], dtype=np.int64)
        ng = build_neighbor_graph(coord, atype, box, self.rcut)
        self.assertEqual(
            edge_multiset(ng),
            [(0, 1, (1.0, 0.0, 0.0)), (1, 0, (-1.0, 0.0, 0.0))],
        )
        ng_free = build_neighbor_graph(coord, atype, None, self.rcut)
        self.assertEqual(int(ng_free.edge_mask.sum()), 0)

    def test_periodic_images_at_large_translations(self) -> None:
        box = np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0) * 8
        coord = np.zeros((2, 2, 3), dtype=np.float32)
        coord[:, :, 0] = [[4800005, 7.5], [0.2, 8388609]]
        types = np.zeros((2, 2), dtype=np.int64)
        for build in (build_neighbor_graph, build_neighbor_graph_ase):
            if build is build_neighbor_graph_ase:
                pytest.importorskip("ase")
            graph = build(coord, types, box, 6.0)
            np.testing.assert_allclose(
                np.sort(graph.edge_vec[graph.edge_mask, 0]),
                [-5.5, -2.5, -0.8, 0.8, 2.5, 5.5],
            )

    def test_translation_parallel_to_a_cell_face(self) -> None:
        """Moving parallel to the x face cannot change its image assignment."""
        box = np.array([[[8.0, 2, 0], [0, 8, 0], [0, 0, 8]]])
        coord = np.array([[[8 - 2**-44, 3, 0], [8 - 3 * 2**-46, 5, 0]]])
        types = np.zeros((1, 2), dtype=np.int64)
        expected = _lattice_edges(coord, box, 8.0)
        for shift in (0, 4, -4):
            points = coord.copy()
            points[0, 0] += shift * box[0, 1]
            graph = build_neighbor_graph(points, types, box, 8.0)
            assert edge_multiset(graph, decimals=6) == expected
            _, count = NeighborStatOP(1, 8.0, True)(points, types, box)
            np.testing.assert_array_equal(count, [[3]])

    def test_sparse_cell_keys_keep_frames_and_padding_separate(self) -> None:
        coord = np.zeros((2, 256, 3))
        coord[:, 1, 0] = 0.5
        coord[:, 2] = 2**21 - 0.5
        coord[:, 3] = 0.1
        types = np.full((2, 256), -1)
        types[:, :3] = 0
        graph = build_bounded_graph(coord, types, None, 1.0, 4, edge_dtype=np.float64)
        np.testing.assert_array_equal(
            graph.edge_index, [[1, 0, 257, 256], [0, 1, 256, 257]]
        )

    def test_carry_all_keeps_more_than_truncated_quartet(self) -> None:
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        # Each mixed row retains at most two neighbors.
        ext_coord, _ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coord, self.atype, self.rcut, [1, 1], mixed_types=True, box=box
        )
        ng_trunc = from_dense_quartet(ext_coord, nlist, mapping)
        ng_all = build_neighbor_graph(self.coord, self.atype, box, self.rcut)
        n_trunc = int(ng_trunc.edge_mask.sum())
        n_all = int(ng_all.edge_mask.sum())
        n_oracle = len(_lattice_edges(self.coord, box, self.rcut))
        self.assertLess(n_trunc, n_all)
        self.assertEqual(n_all, n_oracle)

        ranked = build_bounded_graph(
            self.coord, self.atype, box, self.rcut, 2, edge_dtype=self.coord.dtype
        )
        np.testing.assert_array_equal(
            ranked.edge_index, ng_trunc.edge_index[:, ng_trunc.edge_mask]
        )
        np.testing.assert_array_equal(
            ranked.edge_vec, ng_trunc.edge_vec[ng_trunc.edge_mask]
        )

    def test_ranked_slots_and_exclusions(self) -> None:
        """The mixed limit binds before species assignment or pair exclusions."""
        coord = np.zeros((1, 4, 3))
        coord[0, :, 0] = [0, 1, -1, 1.5]
        atype = np.array([[0, 1, 1, 0]])
        graph = build_bounded_graph(coord, atype, None, 2.0, 2, edge_dtype=np.float64)
        np.testing.assert_array_equal(graph.edge_index[0, :2], [1, 2])
        a, b = type_slots(graph, atype[0], [1, 1])
        self.assertEqual((a.count[0], b.count[0]), (0, 1))

        masked = apply_pair_exclusion(graph, atype[0], PairExclusions(2, [(0, 1)]))
        slots = mixed_slots(masked, 4, preserve_holes=True)
        self.assertEqual(slots.count[0], 0)
        self.assertEqual(slots.slot[0], 1)
        np.testing.assert_array_equal(masked.edge_index, graph.edge_index)
        csr = attach_edge_csr(masked, 4, destination_sorted=masked.destination_sorted)
        active = np.flatnonzero(masked.edge_mask)
        np.testing.assert_array_equal(csr.destination_order[: len(active)], active)
        np.testing.assert_array_equal(np.diff(csr.destination_row_ptr), slots.count)

    def test_ranked_geometry_follows_nodes_and_edges(self) -> None:
        graph = build_bounded_graph(
            self.coord, self.atype, None, 4.0, 2, edge_dtype=np.float32
        )
        graph = attach_edge_csr(graph, 4, destination_sorted=True, presorted=True)
        extended = append_isolated_frames(graph, 4, 1)
        self.assertEqual(extended.selection.centers.shape, (5, 3))
        masked = ranked_graph_view(
            extended, 2, precision="float32", prefix=False, rcut=0.5
        )
        self.assertFalse(masked.edge_mask.any())
        self.assertIsNone(masked.destination_row_ptr)
        self.assertIsNone(masked.source_row_ptr)
        with pytest.raises(ValueError, match="ranked row"):
            compact_nodes(masked, np.array([True, False, True, True, True]))
        empty, _ = compact_nodes(masked, np.zeros(5, dtype=bool))
        self.assertEqual(empty.edge_vec.shape, (0, 3))
        self.assertEqual(empty.selection.displacements.shape, (0, 3))
        self.assertEqual(empty.selection.centers.shape, (0, 3))

    def test_virtual_atoms_excluded(self) -> None:
        # a virtual atom (type < 0) is excluded BOTH as a center (dst) and as a
        # neighbor (src). atom 0 (origin) has in-range neighbors 1 (dist 1.0) and
        # 2 (dist 2.3), so making it virtual actively exercises center-exclusion:
        # without the virtual-center guard, edges 0<-1 and 0<-2 would appear.
        atype = np.array([[-1, 1, 0, 1]], dtype=np.int64)  # atom 0 virtual
        ng = build_neighbor_graph(self.coord, atype, None, self.rcut)
        ei = ng.edge_index[:, ng.edge_mask]
        src, dst = ei[0], ei[1]
        self.assertFalse(bool(np.any(dst == 0)))  # never a center (center exclusion)
        self.assertFalse(bool(np.any(src == 0)))  # never a neighbor (neighbor excl.)
        # the remaining real atoms still neighbor each other (we didn't nuke all edges)
        self.assertGreater(int(ng.edge_mask.sum()), 0)

    def test_min_edges_guard_pads_sparse_frame(self) -> None:
        """Only a frame with a node can supply the endpoint of a guard."""
        for size, guards in ((0, 0), (1, 2)):
            coord = np.zeros((1, size, 3), dtype=np.float64)
            atype = np.zeros((1, size), dtype=np.int64)
            nlist = np.full((1, size, 1), -1, dtype=np.int64)
            for ng in (
                build_neighbor_graph(coord, atype, None, self.rcut),
                from_dense_quartet(coord, nlist, np.arange(size)[None]),
            ):
                self.assertEqual(ng.edge_index.shape, (2, guards))
                self.assertFalse(ng.edge_mask.any())
                self.assertTrue(np.all(ng.edge_vec == 0.0))

    def test_flat_coord_input_matches_rectangular(self) -> None:
        # coord given flattened (nf, nloc*3) must match the (nf, nloc, 3) form.
        coord_flat = self.coord.reshape(1, 4 * 3)
        ng_flat = build_neighbor_graph(coord_flat, self.atype, None, self.rcut)
        ng_rect = build_neighbor_graph(self.coord, self.atype, None, self.rcut)
        self.assertEqual(
            edge_multiset(ng_flat, decimals=6), edge_multiset(ng_rect, decimals=6)
        )


class TestFromDenseQuartet(unittest.TestCase):
    def test_adapter_multiframe_offsets(self) -> None:
        # 2 frames, 2 local atoms each; each atom's only neighbor is the other.
        # Frame 1 has a different separation so its edge_vec differs.
        extended_coord = np.array(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],  # frame 0
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],  # frame 1 (different)
            ]
        )
        nlist = np.array(
            [[[1, -1], [0, -1]], [[1, -1], [0, -1]]], dtype=np.int64
        )  # (2,2,2)
        mapping = np.array([[0, 1], [0, 1]], dtype=np.int64)
        # The masked suffix points back to row zero. Only the active prefix
        # is ordered by center, and each center contributes a single slot.
        ng = from_dense_quartet(
            extended_coord,
            nlist,
            mapping,
            GraphLayout(edge_capacity=nlist.size),
        )
        ng = attach_edge_csr(ng, 4, destination_sorted=True)
        mixed = mixed_slots(ng, 4, preserve_holes=True)
        (species,) = type_slots(ng, np.zeros(4, dtype=np.int64), [2])
        for slots in (mixed, species):
            np.testing.assert_array_equal(slots.count, [1, 1, 1, 1])
            np.testing.assert_array_equal(slots.slot, [0, 0, 0, 0])
        np.testing.assert_array_equal(ng.n_node, np.array([2, 2], dtype=np.int64))
        self.assertEqual(
            edge_multiset(ng, decimals=6),
            [
                (0, 1, (-1.0, 0.0, 0.0)),
                (1, 0, (1.0, 0.0, 0.0)),
                (2, 3, (-2.0, 0.0, 0.0)),
                (3, 2, (2.0, 0.0, 0.0)),
            ],
        )

    def test_adapter_maps_ghost_to_local_owner(self) -> None:
        # 1 local atom (0) + 1 ghost (1) which is a periodic image of atom 0.
        extended_coord = np.array([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])  # (1,2,3)
        nlist = np.array([[[1, -1]]], dtype=np.int64)  # (1, nloc=1, nsel=2)
        with pytest.raises(ValueError, match="owner mapping"):
            graph_from_dense_quartet(extended_coord, np.array([[0, 0]]), nlist, None)
        mapping = np.array([[0, 0]], dtype=np.int64)  # ghost 1 -> owner 0
        ng = from_dense_quartet(extended_coord, nlist, mapping)
        ei = ng.edge_index[:, ng.edge_mask]
        ev = ng.edge_vec[ng.edge_mask]
        self.assertEqual(ei.shape[1], 1)
        # src = local owner of the ghost (0), dst = center (0); vec carries the shift
        self.assertEqual((int(ei[0, 0]), int(ei[1, 0])), (0, 0))
        np.testing.assert_allclose(ev[0], np.array([3.0, 0.0, 0.0]))


@pytest.mark.parametrize(
    ("method", "periodic", "exclude"),
    [
        ("dense", False, (0, 1)),
        ("dense", True, (0, 0)),
        ("ase", False, (0, 1)),
        ("ase", True, (0, 0)),
    ],
)
def test_graph_exclusions_and_canonical_offsets(
    method: str, periodic: bool, exclude: tuple[int, int]
) -> None:
    """Compare each frame's surviving images against a direct lattice enumeration."""
    if method == "ase":
        pytest.importorskip("ase")
    build = build_neighbor_graph if method == "dense" else build_neighbor_graph_ase
    points = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 2.3, 0], [3.5, 0, 0]])
    coord = np.stack((points, points + 0.5))
    atype = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])
    box = np.tile(np.eye(3) * 6, (2, 1, 1)) if periodic else None
    graph = build(
        coord,
        atype,
        box,
        4.0,
        pair_excl=PairExclusions(2, [exclude]),
        canonicalize=True,
    )
    valid = int(graph.edge_mask.sum())
    assert int(graph.destination_row_ptr[-1]) == int(graph.source_row_ptr[-1]) == valid
    assert graph.edge_mask[:valid].all() and not graph.edge_mask[valid:].any()
    destination = graph.edge_index[1, :valid]
    assert np.all(destination[:-1] <= destination[1:])
    types = atype.ravel()
    raw = _lattice_edges(coord, box, 4.0)
    expected = [
        (src, dst, vec)
        for src, dst, vec in raw
        if (types[dst], types[src]) not in (exclude, exclude[::-1])
    ]
    assert raw != expected
    assert edge_multiset(graph, decimals=6) == expected


def test_ase_image_edges() -> None:
    """ASE preserves distinct images and owner indices across frames."""
    neighborlist = pytest.importorskip("ase.neighborlist")

    from deepmd.execution.search.ase import (
        ase_candidates,
    )

    coords = np.array([[[0.0, 0, 0], [1.0, 0, 0]], [[0.5, 0, 0], [2.0, 0, 0]]])
    types = np.array([[0, 1], [1, 0]], dtype=np.int64)
    rcut = 4.0
    cell = np.diag([3.0, 8.0, 8.0])
    neighbors = neighborlist.NewPrimitiveNeighborList(cutoffs=rcut, bothways=True)
    actual = []
    expected = []
    for frame, points in enumerate(coords):
        dst, src, images, shifts, distance = ase_candidates(
            neighbors, points, types[frame], cell, rcut
        )
        indices = np.flatnonzero(distance <= rcut)
        actual.extend(
            (
                2 * frame + dst[k],
                2 * frame + src[k],
                images[k].tolist(),
                shifts[k].tolist(),
            )
            for k in indices
        )
        for i, j, shift in itertools.product(range(2), range(2), (0, -1, 1)):
            image = points[j] + shift * cell[0]
            if 0 < np.linalg.norm(image - points[i]) <= rcut:
                expected.append(
                    (2 * frame + i, 2 * frame + j, image.tolist(), [shift, 0, 0])
                )
    assert sorted(actual) == sorted(expected)

    # A periodic translation before subtraction keeps only one directed
    # endpoint at the inclusive cutoff in float64.
    points = np.array([[[0.002, 0.0, 0.0], [2.002, 0.0, 0.0]]])
    cutoffs = np.full(2, 0.5, dtype=np.float32)
    nl = neighborlist.NewPrimitiveNeighborList(cutoffs, skin=0.0)
    dst, src, _, _, distance = ase_candidates(
        nl, points[0], types[0], np.eye(3) * 3, 1.0
    )
    np.testing.assert_array_equal(dst[distance <= 1.0], [1])
    np.testing.assert_array_equal(src[distance <= 1.0], [0])
