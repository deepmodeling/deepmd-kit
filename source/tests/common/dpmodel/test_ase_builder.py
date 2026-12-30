# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import pytest

pytest.importorskip("ase")


class TestAseCarryAll(unittest.TestCase):
    def _sets(self, ng, nloc):
        # per-center set of (src, rounded edge_vec); real edges only
        ei = ng.edge_index[:, ng.edge_mask]
        ev = ng.edge_vec[ng.edge_mask]
        s = [set() for _ in range(nloc)]
        for k in range(ei.shape[1]):
            s[int(ei[1, k])].add((int(ei[0, k]), tuple(np.round(ev[k], 6))))
        return s

    def test_packed_frames_keep_local_edge_offsets(self) -> None:
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )

        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.3, 0.0, 0.0],
                [0.4, 0.0, 0.0],
            ]
        )
        types = np.array([0, 0, 0, 0, -1])
        graph = build_neighbor_graph_ase(
            coords, types, None, 1.0, n_node=np.array([2, 0, 3]), canonicalize=True
        )
        np.testing.assert_array_equal(graph.n_node, [2, 0, 3])
        edges = graph.edge_index[:, graph.edge_mask]
        self.assertEqual(set(map(tuple, edges.T)), {(0, 1), (1, 0), (2, 3), (3, 2)})
        np.testing.assert_allclose(
            graph.edge_vec[graph.edge_mask], coords[edges[0]] - coords[edges[1]]
        )
        self.assertEqual(len(graph.destination_row_ptr), len(coords) + 1)

    def test_packed_invalid_axes(self):
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )

        coords = np.zeros((2, 3))
        for counts, types in [
            (None, [0, 0]),
            ([-1, 3], [0, 0]),
            ([1], [0, 0]),
            ([2.0], [0, 0]),
            ([[2]], [0, 0]),
            ([2], [0]),
        ]:
            with (
                self.subTest(counts=counts, types=types),
                self.assertRaises(ValueError),
            ):
                build_neighbor_graph_ase(
                    coords,
                    np.asarray(types),
                    None,
                    0.5,
                    n_node=None if counts is None else np.asarray(counts),
                )

    def test_periodic_packed_graph_matches_individual_frames(self):
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )

        xyz = np.array(
            [[0.1, 0, 0], [1.9, 0, 0], [0.1, 0, 0], [2.8, 0, 0], [1.4, 0, 0]]
        )
        types = np.zeros(5, dtype=int)
        boxes = np.array([np.eye(3) * length for length in (2, 4, 3)])
        packed = build_neighbor_graph_ase(
            xyz, types, boxes, 0.5, n_node=np.array([2, 0, 3]), canonicalize=True
        )
        start = edges = 0
        for box, count in zip(boxes, (2, 0, 3), strict=True):
            stop = start + count
            ref = build_neighbor_graph_ase(
                xyz[None, start:stop],
                types[None, start:stop],
                box[None],
                0.5,
                canonicalize=True,
            )
            active = int(ref.edge_mask.sum())
            np.testing.assert_array_equal(
                packed.edge_index[:, edges : edges + active],
                ref.edge_index[:, :active] + start,
            )
            np.testing.assert_allclose(
                packed.edge_vec[edges : edges + active], ref.edge_vec[:active]
            )
            for field in ("destination_row_ptr", "source_row_ptr"):
                np.testing.assert_array_equal(
                    getattr(packed, field)[start : stop + 1],
                    getattr(ref, field) + edges,
                )
            np.testing.assert_array_equal(
                packed.source_order[edges : edges + active],
                ref.source_order[:active] + edges,
            )
            start, edges = stop, edges + active
        assert edges == int(packed.edge_mask.sum()) == 4

    def test_reject_overflowing_node_counts(self):
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )

        with pytest.raises(ValueError, match="n_node"):
            build_neighbor_graph_ase(
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.int64),
                None,
                1.0,
                n_node=np.array([2**63, 2**63], dtype=np.uint64),
            )

    def test_virtual_guard_and_real_pair_exclusion(self):
        from deepmd.dpmodel.neighbor.exclusions import (
            PairExcludeMask,
        )
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )

        for types in ([-3], [-3, 0, 1]):
            coord = np.arange(len(types) * 3, dtype=float).reshape(-1, 3) / 10
            graph = build_neighbor_graph_ase(
                coord,
                np.array(types),
                None,
                1.0,
                n_node=np.array([len(types)]),
                pair_excl=PairExcludeMask(2, [(0, 1)]),
            )
            assert not graph.edge_mask.any()
            reference = build_neighbor_graph_ase(
                coord, np.array(types), None, 1.0, n_node=np.array([len(types)])
            )
            assert reference.edge_mask.sum() == (2 if len(types) == 3 else 0)

    def test_torch_pair_exclusion(self):
        torch = pytest.importorskip("torch")
        from deepmd.dpmodel.neighbor.exclusions import (
            PairExcludeMask,
        )
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )

        types = torch.tensor([-3, 0, 1], device="cpu")
        coord = torch.arange(9, dtype=torch.float64, device="cpu").reshape(3, 3) / 10
        for is_packed in (False, True):
            args = (coord, types) if is_packed else (coord[None], types[None])
            kwargs = {"n_node": types.new_tensor([3])} if is_packed else {}
            native = build_neighbor_graph_ase(*args, None, 1.0, **kwargs)
            masked = build_neighbor_graph_ase(
                *args, None, 1.0, pair_excl=PairExcludeMask(2, [(0, 1)]), **kwargs
            )
            assert native.edge_mask.sum().item() == 2
            assert not masked.edge_mask.any()

    def test_compact_packed_frames_with_empty_nodes(self):
        torch = pytest.importorskip("torch")
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )
        from deepmd.dpmodel.neighbor.graph.graph import (
            compact_nodes,
        )

        for size in (0, 2):
            counts = torch.tensor([0, size])
            coords = torch.zeros((size, 3))
            graph = build_neighbor_graph_ase(
                coords, torch.zeros(size, dtype=torch.int64), None, 1.0, n_node=counts
            )
            compacted, kept = compact_nodes(graph, torch.ones(size, dtype=torch.bool))
            torch.testing.assert_close(compacted.n_node, counts)
            torch.testing.assert_close(kept, torch.arange(size))
            if size:
                torch.testing.assert_close(compacted.edge_index, graph.edge_index)
            else:
                assert compacted.edge_index.shape == (2, 0)
                assert compacted.edge_vec.shape == (0, 3)
            assert compacted.edge_mask.sum().item() == size

    def test_ase_all_empty_exclusions(self):
        from deepmd.dpmodel.neighbor.exclusions import (
            PairExcludeMask,
        )
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph_ase,
        )

        for packed in (False, True):
            shape = (0,) if packed else (2, 0)
            for compact in (False, True):
                for canonical in (False, True):
                    graph = build_neighbor_graph_ase(
                        np.empty((*shape, 3)),
                        np.empty(shape, dtype=int),
                        None,
                        1.0,
                        n_node=np.array([0, 0]) if packed else None,
                        pair_excl=PairExcludeMask(2, exclude_types=[(0, 1)]),
                        compact=compact,
                        canonicalize=canonical,
                    )
                    assert not graph.edge_mask.any()
                    if canonical:
                        np.testing.assert_array_equal(graph.destination_row_ptr, [0])
                        np.testing.assert_array_equal(graph.source_row_ptr, [0])

    def test_ase_matches_intree_carry_all(self) -> None:
        """ASE carry-all builder yields the SAME neighbor set as the in-tree
        carry-all build_neighbor_graph (both carry ALL neighbors in rcut).
        """
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
            build_neighbor_graph_ase,
        )

        rng = np.random.default_rng(3)
        coord = rng.normal(size=(1, 8, 3)) * 2.0
        atype = np.array([[0, 1] * 4], dtype=np.int64)
        box = np.eye(3)[None] * 8.0
        ng_ase = build_neighbor_graph_ase(coord, atype, box, rcut=4.0)
        ng_ref = build_neighbor_graph(coord, atype, box, rcut=4.0)
        self.assertEqual(self._sets(ng_ase, 8), self._sets(ng_ref, 8))

    def test_ase_matches_intree_carry_all_nonperiodic(self) -> None:
        """Non-periodic (box=None): ASE carry-all == in-tree carry-all."""
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
            build_neighbor_graph_ase,
        )

        rng = np.random.default_rng(7)
        coord = rng.normal(size=(1, 6, 3)) * 2.0
        atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
        ng_ase = build_neighbor_graph_ase(coord, atype, None, rcut=4.0)
        ng_ref = build_neighbor_graph(coord, atype, None, rcut=4.0)
        self.assertEqual(self._sets(ng_ase, 6), self._sets(ng_ref, 6))

    def test_ase_excludes_virtual_atoms_like_dense(self) -> None:
        """Virtual atoms (atype < 0) excluded as center AND neighbor.

        The dense reference builder filters virtual atoms during construction;
        the geometric ASE search is type-blind, so the builder must post-filter
        to keep the World-2 "same neighbor set" contract (OutisLi, #5714).
        """
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
            build_neighbor_graph_ase,
        )

        rng = np.random.default_rng(5)
        coord = rng.normal(size=(1, 8, 3)) * 2.0
        atype = np.array([[0, 1, -1, 0, 1, -1, 0, 1]], dtype=np.int64)
        box = np.eye(3)[None] * 8.0
        ng_ase = build_neighbor_graph_ase(coord, atype, box, rcut=4.0)
        ng_ref = build_neighbor_graph(coord, atype, box, rcut=4.0)
        self.assertEqual(self._sets(ng_ase, 8), self._sets(ng_ref, 8))
        # no real edge touches a virtual atom
        ei = ng_ase.edge_index[:, ng_ase.edge_mask]
        flat_atype = atype.reshape(-1)
        assert np.all(flat_atype[ei[0]] >= 0) and np.all(flat_atype[ei[1]] >= 0)

    def test_ase_reuses_complete_neighborhoods(self) -> None:
        """Cached images retain ASE row order and screen current distances."""
        from ase.neighborlist import (
            NewPrimitiveNeighborList,
        )

        from deepmd.dpmodel.neighbor.graph.ase_builder import (
            ase_candidates,
        )

        def neighbors(
            search: NewPrimitiveNeighborList,
            positions: np.ndarray,
            types: np.ndarray,
            cell: np.ndarray | None = None,
        ) -> np.ndarray:
            dst, src, _, _, distance = ase_candidates(
                search, positions, types, cell, 2.0
            )
            return np.stack((dst, src))[:, np.isfinite(distance)]

        nl = NewPrimitiveNeighborList(2.0, skin=0.3)
        coords = np.array([[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]])
        types = np.array([0, -1, 0])
        nl.update(np.zeros(3, dtype=bool), np.zeros((3, 3)), coords)
        np.testing.assert_array_equal(neighbors(nl, coords, types), [[0, 2], [2, 0]])

        # Both atoms can move within the skin and close a gap larger than it.
        pair = np.array([[0.0, 0, 0], [2.4, 0, 0]])
        types = np.array([0, 0])
        self.assertEqual(neighbors(nl, pair, types).shape, (2, 0))
        builds = nl.nupdates
        pair[:, 0] += [0.25, -0.25]
        np.testing.assert_array_equal(neighbors(nl, pair, types), [[0, 1], [1, 0]])
        self.assertEqual(nl.nupdates, builds)

        # Evaluators supply Cartesian positions even when the caller configured
        # ASE for fractional coordinates.
        scaled = NewPrimitiveNeighborList(2.0, skin=0.1, use_scaled_positions=True)
        pair = np.array([[1.0, 0.0, 0.0], [1.8, 0.0, 0.0]])
        np.testing.assert_array_equal(
            neighbors(scaled, pair, types, np.eye(3) * 5), [[0, 1], [1, 0]]
        )

        # With fewer pairs than atoms, ASE sorting may interleave centers.
        sparse = np.zeros((8, 3))
        sparse[:, 0] = [0, 5, 5.25, 15, 20, 25, 30, 0.25]
        nl = NewPrimitiveNeighborList(2.0, sorted=True)
        np.testing.assert_array_equal(
            neighbors(nl, sparse, np.zeros(8, dtype=int)), [[0, 1, 2, 7], [7, 2, 1, 0]]
        )


@pytest.mark.parametrize("skin", [0.1, 0.6])
def test_bounded_ase_distance_ties(skin: float) -> None:
    """The last slot follows image and owner order across ASE list rebuilds."""
    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

    from deepmd.dpmodel.neighbor.graph import (
        build_bounded_graph,
    )
    from deepmd.dpmodel.neighbor.graph.ase_builder import (
        ase_image_edges,
    )

    search = NewPrimitiveNeighborList(1.0, skin=skin)
    types = np.array([[0, 1, 0, 1, 0]])
    box = np.diag([9.0, 8.0, 7.0])[None]
    coords = np.array([[0, 0, 0], [0, 0.45, 0], [0, 0, 0.75], [1, 0, 0], [-1, 0, 0]])
    # At x=2 and x=3 both tied atoms are local. At x=8 atom 3 is an
    # image, so local atom 4 precedes it despite its larger owner index.
    for shift, dx, last in (
        (2, 0, 3),
        (3, 0, 3),
        (3, -(2**-20), 3),
        (3, 2**-20, 4),
        (8, 0, 4),
    ):
        positions = coords[None] + shift
        positions[0, 3, 0] += dx
        edges = ase_image_edges(search, positions, types, box, 3.0, limit=3)
        expected = build_bounded_graph(
            positions, types, box, 3.0, 3, edge_dtype=positions.dtype
        )
        np.testing.assert_array_equal(edges.src[edges.dst == 0], [1, 2, last])
        np.testing.assert_array_equal([edges.src, edges.dst], expected.edge_index)
        np.testing.assert_array_equal(
            edges.images - edges.centers[edges.dst], expected.edge_vec
        )

    # Each row has six equidistant self-images. The four single-axis
    # translations precede the two diagonals in integer shell order.
    a, b, c = np.array([[1, 1, 0], [1, 0, 1], [4, -4, -4]], dtype=float)
    positions = np.array([[0, 0, 0], c / 2])[None]
    box = np.stack((a, b, c))[None]
    edges = ase_image_edges(search, positions, types[:, :2], box, np.sqrt(2), limit=5)
    np.testing.assert_array_equal(edges.dst, np.repeat([0, 1], 5))
    np.testing.assert_array_equal(edges.src, edges.dst)
    np.testing.assert_array_equal(
        edges.images - edges.centers[edges.dst], np.tile([-a, -b, b, a, b - a], (2, 1))
    )


@pytest.mark.parametrize("packed", [False, True])
def test_periodic_cell_gradient(packed):
    torch = pytest.importorskip("torch")
    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph_ase,
    )

    coord = torch.tensor([[0.1, 0.0, 0.0], [1.9, 0.0, 0.0]], dtype=torch.float64)
    box = torch.eye(3, dtype=coord.dtype)[None] * 2
    if packed:
        box = torch.cat([box, 1.5 * box])
    else:
        coord = coord[None]
    types = torch.zeros(coord.shape[:-1], dtype=torch.int64)
    strain = torch.zeros((), dtype=coord.dtype, requires_grad=True)
    scale = 1 + strain * coord.new_tensor([1.0, 0.0, 0.0])
    graph = build_neighbor_graph_ase(
        coord * scale,
        types,
        box * scale,
        0.5,
        n_node=torch.tensor([2, 0]) if packed else None,
    )
    loss = graph.edge_vec[graph.edge_mask].square().sum()
    loss.backward()
    assert loss.item() == pytest.approx(0.08)
    assert strain.grad.item() == pytest.approx(0.16)
