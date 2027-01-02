# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import array_api_strict
import numpy as np

from deepmd.dpmodel.neighbor.local.graph import (
    compact_nodes,
)
from deepmd.execution.geometry.candidates import (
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
        for xp in (np, array_api_strict):
            ng = neighbor_graph_from_ijs(
                i,
                j,
                S,
                xp.asarray(coord),
                xp.asarray(box),
                nframe_id=np.zeros_like(i),
                n_node=xp.asarray([2]),
            )
            # coord[1] + (-1,0,0)@box - coord[0] = 5.5 - 6 - 0.5 = -1.0
            np.testing.assert_allclose(
                np.asarray(ng.edge_vec)[np.asarray(ng.edge_mask)], [[-1.0, 0.0, 0.0]]
            )

    def test_compact_empty_frame(self) -> None:
        """Dropping all nodes also removes the guard edges and their CSR entries."""
        xp = array_api_strict
        empty = xp.zeros(0, dtype=xp.int64)
        for size in (0, 2):
            graph = neighbor_graph_from_ijs(
                empty,
                empty,
                xp.zeros((0, 3), dtype=xp.int64),
                xp.zeros((size, 3)),
                None,
                nframe_id=empty,
                n_node=xp.asarray([size]),
                with_csr=True,
            )
            self.assertEqual(graph.edge_index.shape, (2, 2 if size else 0))
            graph, _ = compact_nodes(graph, xp.zeros(size, dtype=xp.bool))
            self.assertEqual(graph.edge_vec.shape, (0, 3))
            np.testing.assert_array_equal(graph.destination_row_ptr, [0])
            np.testing.assert_array_equal(graph.source_row_ptr, [0])
