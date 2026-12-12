# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import pytest

from deepmd.dpmodel.utils.neighbor_graph import (
    neighbor_graph_from_ijs,
)


class TestFromIjs(unittest.TestCase):
    def test_edge_vec_and_index(self) -> None:
        """src=j, dst=i, edge_vec = coord[j] + S@box - coord[i] (single frame, S=0)."""
        coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], [0, 2.0, 0]]])  # (1,3,3)
        box = np.eye(3)[None] * 6.0
        i = np.array([0, 1])  # center
        j = np.array([1, 0])  # neighbor
        S = np.array([[0, 0, 0], [0, 0, 0]], dtype=np.int64)
        ng = neighbor_graph_from_ijs(
            i, j, S, coord, box, nframe_id=np.zeros(2, np.int64), n_node=np.array([3])
        )
        np.testing.assert_array_equal(ng.edge_index[0][ng.edge_mask], j)  # src
        np.testing.assert_array_equal(ng.edge_index[1][ng.edge_mask], i)  # dst
        np.testing.assert_allclose(
            ng.edge_vec[ng.edge_mask][0], coord[0, 1] - coord[0, 0]
        )

    def test_periodic_shift_in_edge_vec(self) -> None:
        """A nonzero S contributes S@box to edge_vec (image neighbor)."""
        coord = np.array([[[0.5, 0, 0], [5.5, 0, 0]]])  # (1,2,3)
        box = np.eye(3)[None] * 6.0
        i = np.array([0])
        j = np.array([1])
        S = np.array([[-1, 0, 0]], dtype=np.int64)
        ng = neighbor_graph_from_ijs(
            i, j, S, coord, box, nframe_id=np.zeros(1, np.int64), n_node=np.array([2])
        )
        # coord[1] + (-1,0,0)@box - coord[0] = 5.5 - 6 - 0.5 = -1.0
        np.testing.assert_allclose(
            ng.edge_vec[ng.edge_mask][0], np.array([-1.0, 0.0, 0.0])
        )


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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.neighbor_graph import (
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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.neighbor_graph import (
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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.neighbor_graph import (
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

    def test_virtual_guard_and_real_pair_exclusion(self):
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.exclude_mask import (
            PairExcludeMask,
        )
        from deepmd.dpmodel.utils.neighbor_graph import (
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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.exclude_mask import (
            PairExcludeMask,
        )
        from deepmd.dpmodel.utils.neighbor_graph import (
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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.neighbor_graph import (
            build_neighbor_graph_ase,
        )
        from deepmd.dpmodel.utils.neighbor_graph.graph import (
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
            torch.testing.assert_close(compacted.edge_index, graph.edge_index)
            assert compacted.edge_mask.sum().item() == size

    def test_ase_all_empty_exclusions(self):
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.exclude_mask import (
            PairExcludeMask,
        )
        from deepmd.dpmodel.utils.neighbor_graph import (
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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.neighbor_graph import (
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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.neighbor_graph import (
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
        pytest.importorskip("ase")
        from deepmd.dpmodel.utils.neighbor_graph import (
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


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("packed", [False, True])
def test_periodic_cell_gradient(packed):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ase")
    from deepmd.dpmodel.utils.neighbor_graph import (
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
