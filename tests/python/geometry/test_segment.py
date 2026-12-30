# SPDX-License-Identifier: LGPL-3.0-or-later
"""Segment reductions on sparse frame and edge axes."""

from types import (
    ModuleType,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    segment_max,
    segment_mean,
    segment_sum,
)


@pytest.mark.parametrize("xp", [np, torch])
def test_empty_segments_and_trailing_dimensions(xp: ModuleType) -> None:
    values = xp.asarray([[2.0, -1.0], [9.0, -4.0], [4.0, -5.0]])
    ids = xp.asarray([0, 2, 0])
    np.testing.assert_array_equal(
        segment_sum(values, ids, 3), [[6, -6], [0, 0], [9, -4]]
    )
    np.testing.assert_array_equal(
        segment_mean(values, ids, 3), [[3, -3], [0, 0], [9, -4]]
    )
    np.testing.assert_array_equal(
        segment_max(values, ids, 3), [[4, -1], [-np.inf, -np.inf], [9, -4]]
    )
    np.testing.assert_array_equal(segment_max(values[:, 1], ids, 3), [-1, -np.inf, -4])


def test_segment_matrix_sum() -> None:
    data = np.arange(36).reshape(4, 3, 3)
    ids = np.array([0, 0, 0, 1])
    result = segment_sum(data, ids, 2)
    np.testing.assert_array_equal(result, np.stack((data[:3].sum(axis=0), data[-1])))
