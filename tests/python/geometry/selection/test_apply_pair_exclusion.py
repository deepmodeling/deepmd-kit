# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric exclusions on graph edges, dependent angles and selected rows."""

from dataclasses import (
    replace,
)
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

    graph = replace(
        graph,
        angle_index=xp.asarray([[0, 1], [1, 2]]),
        angle_mask=xp.asarray([1, 1], dtype=xp.int32),
    )
    masked = apply_pair_exclusion(graph, types, exclusion)
    np.testing.assert_array_equal(masked.angle_mask, [0, 1])
    assert masked.angle_index is graph.angle_index
    compact = apply_pair_exclusion(graph, types, exclusion, compact=True)
    np.testing.assert_array_equal(compact.angle_index, [[0], [1]])
    np.testing.assert_array_equal(compact.angle_mask, [1])
    # Without a matching pair the guard still drops and both angles survive.
    compact = apply_pair_exclusion(graph, xp.zeros_like(types), exclusion, compact=True)
    np.testing.assert_array_equal(compact.edge_mask, [1, 1, 1, 1])
    np.testing.assert_array_equal(compact.angle_index, graph.angle_index)
    np.testing.assert_array_equal(compact.angle_mask, graph.angle_mask)


@pytest.mark.parametrize(
    ("index", "mask", "error"),
    [
        (np.array([[0], [1]]), None, "both be set or both be None"),
        (None, np.array([1]), "both be set or both be None"),
        (np.array([[0, 1], [1, 2]]), np.array([1]), "disagree on A"),
        (np.array([[0, 1]]), np.array([1, 1]), r"shape \(2, A\)"),
    ],
)
def test_invalid_angle_fields(
    index: np.ndarray | None, mask: np.ndarray | None, error: str
) -> None:
    graph = replace(_graph(np), angle_index=index, angle_mask=mask)
    with pytest.raises(ValueError, match=error):
        apply_pair_exclusion(
            graph, np.array([0, 1, 0, 0]), PairExcludeMask(2, [(0, 1)]), compact=True
        )


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_exclusion_keeps_slot_and_image_indices(backend: str) -> None:
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    """Image 3 changes type between frames. Empty slots keep their position."""
    rows = xp.asarray([[[1, 2, 3, -1], [0, 3, -1, -1]]] * 2)
    types = xp.asarray([[0, 1, 0, 1], [0, 1, 0, 0]])
    exclude = PairExcludeMask(2, [(0, 1)])
    assert apply_pair_exclusion_nlist(rows, types, None) is rows
    assert apply_pair_exclusion_nlist(rows, types, PairExcludeMask(2, [])) is rows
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
