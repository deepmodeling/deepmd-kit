# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full and bounded neighborhoods, periodic images and explicit candidate rows."""

import itertools
import unittest

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    append_isolated_frames,
    apply_pair_exclusion,
    attach_edge_csr,
    build_bounded_graph,
    build_neighbor_graph,
    build_neighbor_graph_ase,
    compact_nodes,
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    mixed_slots,
    rank_candidate_rows,
    ranked_graph_view,
    type_slots,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)


def brute_force_neighbor_sets(coord, box, rcut):
    """Independent all-pairs oracle: per center i, the set of (local-owner j,
    rounded edge_vec) within rcut. edge_vec = coord[j] + S@box - coord[i].
    """
    nloc = coord.shape[0]
    if box is None:
        shells = [np.zeros(3, dtype=np.int64)]
    else:
        h = np.min(np.abs(np.diag(box)))
        n = int(np.ceil(rcut / h))
        shells = [
            np.array(s, dtype=np.int64)
            for s in itertools.product(range(-n, n + 1), repeat=3)
        ]
    sets = [set() for _ in range(nloc)]
    for s in shells:
        sc = np.zeros(3) if box is None else s.astype(float) @ box
        for i in range(nloc):
            for j in range(nloc):
                vec = coord[j] + sc - coord[i]
                r = np.linalg.norm(vec)
                if r <= rcut and (i != j or np.any(s)):
                    sets[i].add((j, tuple(np.round(vec, 6))))
    return sets


def graph_neighbor_sets(ng, nloc: int, frame: int = 0) -> list[set]:
    """Per-frame neighbor sets (src/dst de-offset to local [0, nloc)); real edges only.

    Selects the edges whose dst lives in frame ``frame``'s node block
    ``[frame*nloc, (frame+1)*nloc)`` and de-offsets indices, so the result is
    directly comparable to a single-frame oracle.
    """
    off = frame * nloc
    ei = ng.edge_index[:, ng.edge_mask]
    ev = ng.edge_vec[ng.edge_mask]
    sets = [set() for _ in range(nloc)]
    for k in range(ei.shape[1]):
        src, dst = int(ei[0, k]), int(ei[1, k])
        if off <= dst < off + nloc:
            sets[dst - off].add((src - off, tuple(np.round(ev[k], 6))))
    return sets


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_candidate_ranking_uses_original_width(backend: str) -> None:
    """Compact ranking follows the native sort of the untrimmed rows."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    width = 512
    counts = np.array([33, 0, 4])
    rows = np.full((3, width), np.inf)
    rows[0, : counts[0]] = 1 + np.arange(counts[0]) % 2
    rows[2, : counts[2]] = [1, 1, 2, 1]
    distance = rows[np.arange(width) < counts[:, None]]
    ids, slots = rank_candidate_rows(
        xp.asarray(distance), xp.asarray(counts), 3, 1.0, width=width
    )
    order = np.asarray(xp.argsort(xp.asarray(rows), axis=-1))
    expected = np.concatenate((order[0, :3], order[2, :3] + counts[0]))
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(slots, [0, 1, 2, 0, 1, 2])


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
        # atom 2 at y=2.3 (not 2.0): avoids a degenerate pair sitting exactly at
        # rcut under PBC (box 6, image distance 6-2=4==rcut), where strict-< vs
        # <= cutoff conventions disagree. Real geometries never sit exactly at rcut.
        self.coord = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.3, 0.0], [3.5, 0.0, 0.0]],
            dtype=np.float64,
        ).reshape(1, 4, 3)
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)

    def test_nonperiodic_matches_brute_force(self) -> None:
        ng = build_neighbor_graph(self.coord, self.atype, None, self.rcut)
        np.testing.assert_array_equal(ng.n_node, np.array([4], dtype=np.int64))
        self.assertEqual(
            graph_neighbor_sets(ng, 4),
            brute_force_neighbor_sets(self.coord[0], None, self.rcut),
        )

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
            graph_neighbor_sets(canonical, 4),
            graph_neighbor_sets(generic, 4),
        )

    def test_periodic_matches_brute_force(self) -> None:
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        ng = build_neighbor_graph(self.coord, self.atype, box, self.rcut)
        self.assertEqual(
            graph_neighbor_sets(ng, 4),
            brute_force_neighbor_sets(self.coord[0], box[0], self.rcut),
        )

    def test_neighbor_only_across_periodic_boundary(self) -> None:
        # DISCRIMINATING PBC case: a pair that is a neighbor ONLY across the
        # boundary. atoms at x=0.5 and x=5.5 in a box of 6: direct distance 5.0 >
        # rcut=4 (NOT a direct neighbor), but the minimum image is 1.0 < rcut.
        # A build that ignored periodic images would find ZERO edges here.
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        coord = np.array([[0.5, 0.0, 0.0], [5.5, 0.0, 0.0]], dtype=np.float64).reshape(
            1, 2, 3
        )
        atype = np.array([[0, 0]], dtype=np.int64)
        ng = build_neighbor_graph(coord, atype, box, self.rcut)
        got = graph_neighbor_sets(ng, 2)  # per-center list of neighbor sets
        # each atom's ONLY neighbor is the other's periodic image, at +-1.0
        want = [{(1, (-1.0, 0.0, 0.0))}, {(0, (1.0, 0.0, 0.0))}]
        self.assertEqual(got, want)
        # the direct (non-image) separation of 5.0 must NOT appear as an edge
        ev = ng.edge_vec[ng.edge_mask]
        self.assertFalse(bool(np.any(np.linalg.norm(ev, axis=1) > 4.0)))
        # independent brute-force oracle agrees on the cross-boundary environment
        self.assertEqual(got, brute_force_neighbor_sets(coord[0], box[0], self.rcut))
        # and WITHOUT the box the same atoms are NOT neighbors (direct 5.0 > rcut)
        ng_free = build_neighbor_graph(coord, atype, None, self.rcut)
        self.assertEqual(int(ng_free.edge_mask.sum()), 0)

    def test_edge_vec_within_rcut(self) -> None:
        ng = build_neighbor_graph(self.coord, self.atype, None, self.rcut)
        ev = ng.edge_vec[ng.edge_mask]
        self.assertTrue(np.all(np.linalg.norm(ev, axis=1) < self.rcut))

    def test_carry_all_keeps_more_than_truncated_quartet(self) -> None:
        # A supplied row can omit neighbors inside the physical cutoff.
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        # sel=1 per type -> heavily truncates under PBC (many images within rcut).
        ext_coord, _ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coord, self.atype, self.rcut, [1, 1], mixed_types=True, box=box
        )
        ng_trunc = from_dense_quartet(ext_coord, nlist, mapping)
        ng_all = build_neighbor_graph(self.coord, self.atype, box, self.rcut)
        n_trunc = int(ng_trunc.edge_mask.sum())
        n_all = int(ng_all.edge_mask.sum())
        n_oracle = sum(
            len(s) for s in brute_force_neighbor_sets(self.coord[0], box[0], self.rcut)
        )
        # the truncated converter loses edges; the carry-all search recovers them all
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

        masked = apply_pair_exclusion(graph, atype[0], PairExcludeMask(2, [(0, 1)]))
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
            self.coord, self.atype, None, 4.0, 2, edge_dtype=np.float32, with_csr=True
        )
        extended = append_isolated_frames(graph, 4, 1)
        self.assertEqual(extended.selection.centers.shape, (5, 3))
        masked = ranked_graph_view(
            extended, 2, precision="float32", prefix=False, rcut=0.5
        )
        self.assertFalse(masked.edge_mask.any())
        self.assertIsNone(masked.destination_row_ptr)
        self.assertIsNone(masked.source_row_ptr)
        empty, _ = compact_nodes(masked, np.zeros(5, dtype=bool))
        self.assertEqual(empty.edge_vec.shape, (0, 3))
        self.assertEqual(empty.selection.displacements.shape, (0, 3))
        self.assertEqual(empty.selection.centers.shape, (0, 3))

    def test_multiframe_per_frame_neighbor_sets(self) -> None:
        # Frames have equal atom counts and different edge counts.
        coord_b = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.5, 1.5, 0.0]],
            dtype=np.float64,
        ).reshape(1, 4, 3)
        coord2 = np.concatenate([self.coord, coord_b], axis=0)  # (2,4,3), DIFFERENT
        atype2 = np.concatenate([self.atype, self.atype], axis=0)
        ng = build_neighbor_graph(coord2, atype2, None, self.rcut)
        np.testing.assert_array_equal(ng.n_node, np.array([4, 4], dtype=np.int64))
        # each frame's edges match THAT frame's own brute-force oracle
        self.assertEqual(
            graph_neighbor_sets(ng, 4),
            brute_force_neighbor_sets(coord2[0], None, self.rcut),
        )
        self.assertEqual(
            graph_neighbor_sets(ng, 4, 1),
            brute_force_neighbor_sets(coord2[1], None, self.rcut),
        )
        # the two frames are genuinely different environments (different edge sets)
        self.assertNotEqual(
            graph_neighbor_sets(ng, 4),
            graph_neighbor_sets(ng, 4, 1),
        )
        # node-offset invariant: frame-0 edges in [0,4), frame-1 in [4,8)
        ei = ng.edge_index[:, ng.edge_mask]
        self.assertTrue(np.all(ei[:, ei[1] < 4] < 4))
        self.assertTrue(np.all(ei[:, ei[1] >= 4] >= 4))

    def test_multiframe_periodic_per_frame(self) -> None:
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        coord2 = np.concatenate([self.coord, self.coord + 0.3], axis=0)  # different
        atype2 = np.concatenate([self.atype, self.atype], axis=0)
        box2 = np.concatenate([box, box], axis=0)
        ng = build_neighbor_graph(coord2, atype2, box2, self.rcut)
        for f in (0, 1):
            self.assertEqual(
                graph_neighbor_sets(ng, 4, f),
                brute_force_neighbor_sets(coord2[f], box2[f], self.rcut),
            )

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
            graph_neighbor_sets(ng_flat, 4), graph_neighbor_sets(ng_rect, 4)
        )

    def test_static_capacity_padding(self) -> None:
        ng = build_neighbor_graph(
            self.coord,
            self.atype,
            None,
            self.rcut,
            layout=GraphLayout(edge_capacity=64),
        )
        self.assertEqual(ng.edge_index.shape[1], 64)
        self.assertEqual(ng.edge_vec.shape[0], 64)
        # exactly the real edges are marked, padded compactly at the tail
        n_real = sum(
            len(s) for s in brute_force_neighbor_sets(self.coord[0], None, self.rcut)
        )
        self.assertEqual(int(ng.edge_mask.sum()), n_real)
        self.assertTrue(bool(np.all(ng.edge_mask[:n_real])))
        self.assertFalse(bool(np.any(ng.edge_mask[n_real:])))
        # masked-out tail contributes no real edges
        self.assertTrue(np.all(ng.edge_vec[~ng.edge_mask] == 0.0))


class TestFromDenseQuartet(unittest.TestCase):
    def test_adapter_on_handmade_quartet(self) -> None:
        # 2 local atoms, no ghosts; each is the other's only neighbor.
        extended_coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])  # (1,2,3)
        nlist = np.array([[[1, -1], [0, -1]]], dtype=np.int64)  # (1,2,2)
        mapping = np.array([[0, 1]], dtype=np.int64)  # (1,2) local->self
        ng = from_dense_quartet(extended_coord, nlist, mapping)
        ei = ng.edge_index[:, ng.edge_mask]
        ev = ng.edge_vec[ng.edge_mask]
        got = {
            (int(ei[0, k]), int(ei[1, k]), tuple(np.round(ev[k], 6)))
            for k in range(ei.shape[1])
        }
        want = {
            (1, 0, (1.0, 0.0, 0.0)),  # center 0, neighbor 1, vec = r1 - r0
            (0, 1, (-1.0, 0.0, 0.0)),  # center 1, neighbor 0, vec = r0 - r1
        }
        self.assertEqual(got, want)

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
        ng = from_dense_quartet(extended_coord, nlist, mapping)
        np.testing.assert_array_equal(ng.n_node, np.array([2, 2], dtype=np.int64))
        ei = ng.edge_index[:, ng.edge_mask]
        ev = ng.edge_vec[ng.edge_mask]
        per = {}
        for k in range(ei.shape[1]):
            per[(int(ei[0, k]), int(ei[1, k]))] = tuple(np.round(ev[k], 6))
        # frame 0 nodes {0,1} with sep 1.0; frame 1 nodes {2,3} with sep 2.0
        self.assertEqual(per[(1, 0)], (1.0, 0.0, 0.0))
        self.assertEqual(per[(0, 1)], (-1.0, 0.0, 0.0))
        self.assertEqual(per[(3, 2)], (2.0, 0.0, 0.0))
        self.assertEqual(per[(2, 3)], (-2.0, 0.0, 0.0))

    def test_adapter_maps_ghost_to_local_owner(self) -> None:
        # 1 local atom (0) + 1 ghost (1) which is a periodic image of atom 0.
        extended_coord = np.array([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])  # (1,2,3)
        nlist = np.array([[[1, -1]]], dtype=np.int64)  # (1, nloc=1, nsel=2)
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
    [("dense", False, (0, 1)), ("dense", True, (0, 0)), ("ase", False, (0, 1))],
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
        pair_excl=PairExcludeMask(2, [exclude]),
        canonicalize=True,
    )
    valid = int(graph.edge_mask.sum())
    assert int(graph.destination_row_ptr[-1]) == int(graph.source_row_ptr[-1]) == valid
    assert graph.edge_mask[:valid].all() and not graph.edge_mask[valid:].any()
    destination = graph.edge_index[1, :valid]
    assert np.all(destination[:-1] <= destination[1:])
    for frame, types in enumerate(atype):
        raw = brute_force_neighbor_sets(
            coord[frame], box[frame] if periodic else None, 4.0
        )
        expected = [
            {
                (src, vec)
                for src, vec in row
                if (types[dst], types[src]) not in (exclude, exclude[::-1])
            }
            for dst, row in enumerate(raw)
        ]
        assert raw != expected
        assert graph_neighbor_sets(graph, 4, frame) == expected
