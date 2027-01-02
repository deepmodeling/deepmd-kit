# SPDX-License-Identifier: LGPL-3.0-or-later
from types import (
    ModuleType,
)

import numpy as np
import pytest
import torch

from deepmd.tensors.segments import (
    segment_max,
    segment_mean,
    segment_softmax,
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


class TestSegmentSoftmax:
    def test_matches_dense(self) -> None:
        logits = np.array([1.0, 2.0, 0.5, -1.0])
        ids = np.array([0, 0, 0, 1], dtype=np.int64)
        w = segment_softmax(logits, ids, 2)
        ref0 = np.exp(np.array([1.0, 2.0, 0.5]) - 2.0)
        ref0 = ref0 / ref0.sum()
        np.testing.assert_allclose(w[:3], ref0, atol=1e-12)
        np.testing.assert_allclose(w[3], 1.0, atol=1e-12)

    def test_stable_large_logits(self) -> None:
        logits = np.array([1e30, 1e30, 1000.0, 1001.0])
        weights = segment_softmax(logits, np.array([0, 0, 1, 1]), 2)
        expected = [0.5, 0.5, 1.0 / (1 + np.e), np.e / (1 + np.e)]
        np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("xp", [np, torch])
    def test_masked_channels_and_empty_segments(self, xp: ModuleType) -> None:
        """Large masked entries cannot change another entry's denominator."""
        logits = np.array([[1.0, 2.0], [4.0, 0.5], [1e5, 1e5], [3.0, -0.4], [1.0, 0.1]])
        ids = np.array([0, 1, 0, 0, 2])
        mask = np.array([True, True, False, True, False])
        actual = segment_softmax(
            xp.asarray(logits), xp.asarray(ids), 4, mask=xp.asarray(mask)
        )
        expected = np.zeros_like(logits)
        weights = np.exp(logits[[0, 3]] - logits[[0, 3]].max(axis=0))
        expected[[0, 3]] = weights / weights.sum(axis=0)
        expected[1] = 1.0
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-15)
