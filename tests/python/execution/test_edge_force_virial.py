# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scatter directed edge derivatives onto nodes with explicit frame ownership."""

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    edge_force_virial,
)


def test_ragged_force_and_source_virial() -> None:
    """The empty middle frame and both padded axes contribute exactly zero."""
    # The last real edge reaches the last physical node. Invalid endpoints
    # on the guard must be masked before accumulation.
    src = np.array([1, 0, 4, 5, 7, 99])
    dst = np.array([0, 1, 3, 4, 6, 77])
    displacement = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [9, 9, 9]],
        dtype=np.float64,
    )
    grad = np.array(
        [[0.5, 0.2, 0], [0.3, 0, 0.1], [0, 0, 0.7], [0.1, 0, 0], [0, 0.2, 0], [7, 7, 7]]
    )
    force, atomic, frame = edge_force_virial(
        grad,
        displacement,
        np.stack((src, dst)),
        np.array([True] * 5 + [False]),
        np.array([3, 0, 5]),
        node_capacity=10,
    )
    expected_force = np.zeros((10, 3))
    expected_atomic = np.zeros((10, 3, 3))
    for edge in range(5):
        expected_force[dst[edge]] += grad[edge]
        expected_force[src[edge]] -= grad[edge]
        expected_atomic[src[edge]] -= np.outer(grad[edge], displacement[edge])
    np.testing.assert_allclose(force, expected_force)
    np.testing.assert_allclose(atomic, expected_atomic)
    expected_frame = np.stack(
        [expected_atomic[:3].sum(0), np.zeros((3, 3)), expected_atomic[3:8].sum(0)]
    )
    np.testing.assert_allclose(frame, expected_frame)


@pytest.mark.parametrize("counts", [[0], [3], [2, 3]])
def test_only_masked_edges(counts: list[int]) -> None:
    """An empty rank and isolated nodes have no response to guard gradients."""
    force, atomic, frame = edge_force_virial(
        np.full((2, 3), 7.0),
        np.full((2, 3), 9.0),
        np.zeros((2, 2), dtype=np.int64),
        np.zeros(2, dtype=np.bool_),
        np.array(counts),
    )
    np.testing.assert_array_equal(force, np.zeros((sum(counts), 3)))
    np.testing.assert_array_equal(atomic, np.zeros((sum(counts), 3, 3)))
    np.testing.assert_array_equal(frame, np.zeros((len(counts), 3, 3)))
