# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric exclusions on graph edges and selected rows."""

from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    apply_pair_exclusion,
    attach_edge_csr,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
)


def _graph(xp: Any) -> NeighborGraph:
    # Edges 0 and 3 are opposite directions of an excluded pair. Edge 4
    # is a guard. Distinct vectors expose incorrect payload permutations.
    return NeighborGraph(
        n_node=xp.asarray([4]),
        edge_index=xp.asarray([[1, 2, 3, 0, 0], [0, 0, 0, 1, 0]]),
        edge_vec=xp.arange(15, dtype=xp.float64).reshape(5, 3),
        edge_mask=xp.asarray([True, True, True, True, False]),
    )


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_edge_mask_and_compaction(backend: str) -> None:
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    graph = attach_edge_csr(_graph(xp), 4)
    types = xp.asarray([0, 1, 0, 0])
    exclusion = PairExcludeMask(2, [(0, 1)])
    assert apply_pair_exclusion(graph, types, None) is graph
    assert apply_pair_exclusion(graph, types, PairExcludeMask(2, [])) is graph
    masked = apply_pair_exclusion(graph, types, exclusion)
    np.testing.assert_array_equal(masked.edge_mask, [0, 1, 1, 0, 0])
    repeated = apply_pair_exclusion(masked, types, exclusion)
    np.testing.assert_array_equal(repeated.edge_mask, [0, 1, 1, 0, 0])
    np.testing.assert_array_equal(graph.edge_mask, [1, 1, 1, 1, 0])
    assert masked.edge_index is graph.edge_index
    assert masked.edge_vec is graph.edge_vec
    assert masked.destination_order is masked.destination_row_ptr is None
    assert masked.source_order is masked.source_row_ptr is None
    assert not masked.destination_sorted
    compact = apply_pair_exclusion(graph, types, exclusion, compact=True)
    np.testing.assert_array_equal(compact.edge_index, [[2, 3], [0, 0]])
    np.testing.assert_array_equal(compact.edge_vec, graph.edge_vec[1:3])
    np.testing.assert_array_equal(compact.edge_mask, [1, 1])

    compact = apply_pair_exclusion(graph, xp.zeros_like(types), exclusion, compact=True)
    np.testing.assert_array_equal(compact.edge_mask, [1, 1, 1, 1])


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_exclusion_keeps_slot_and_image_indices(backend: str) -> None:
    """Image 3 changes type between frames. Empty slots keep their position."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    rows = xp.asarray([[[1, 2, 3, -1], [0, 3, -1, -1]]] * 2)
    types = xp.asarray([[0, 1, 0, 1], [0, 1, 0, 0]])
    exclude = PairExcludeMask(2, [(0, 1)])
    assert apply_pair_exclusion_nlist(rows, types, None) is rows
    assert apply_pair_exclusion_nlist(rows, types, PairExcludeMask(2, [])) is rows
    padded = exclude.call(xp.asarray([[[1], [0], [-1]]]), xp.asarray([[0, 1, -4]]))
    np.testing.assert_array_equal(padded, [[[0], [0], [1]]])
    kept = apply_pair_exclusion_nlist(rows, types, exclude)
    np.testing.assert_array_equal(
        kept,
        [
            [[-1, 2, -1, -1], [-1, 3, -1, -1]],
            [[-1, 2, 3, -1], [-1, -1, -1, -1]],
        ],
    )
    np.testing.assert_array_equal(
        apply_pair_exclusion_nlist(kept, types, exclude), kept
    )
    np.testing.assert_array_equal(
        apply_pair_exclusion_nlist(rows, types, PairExcludeMask(4, [(2, 3)])), rows
    )
