# SPDX-License-Identifier: LGPL-3.0-or-later
"""Segmented softmax and attention tiles."""

from types import (
    ModuleType,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    segment_softmax,
)
from deepmd.dpmodel.neighbor.graph.attention import (
    attention_tiles,
)


class TestSegmentSoftmax:
    def test_matches_dense(self) -> None:
        logits = np.array([1.0, 2.0, 0.5, -1.0])
        ids = np.array([0, 0, 0, 1], dtype=np.int64)
        w = segment_softmax(logits, ids, 2)
        ref0 = np.exp(np.array([1.0, 2.0, 0.5]) - 2.0)
        ref0 = ref0 / ref0.sum()
        np.testing.assert_allclose(w[:3], ref0, atol=1e-12)
        np.testing.assert_allclose(w[3], 1.0, atol=1e-12)

    @pytest.mark.parametrize("presorted", [False, True])
    def test_attention_tiles_with_vacancies(self, presorted: bool) -> None:
        """Short and long rows share blocks without sharing softmax denominators."""
        rng = np.random.default_rng(42)
        dst = rng.permutation(np.repeat(np.arange(3), [3, 64, 5]))
        if presorted:
            dst.sort()
        active = np.arange(dst.size) % 11 != 0
        query, key, value = rng.normal(size=(3, dst.size, 4))
        tiles = attention_tiles(dst, active, 3, presorted=presorted)
        vacancies = np.arange(dst.size) % 3
        weights = tiles.softmax(tiles.dot(query, key), vacant_count=vacancies)
        result = tiles.combine(weights, value)
        expected = np.zeros_like(value)
        for center in range(3):
            take = active & (dst == center)
            ex = np.exp(query[take] @ key[take].T)
            denom = ex.sum(axis=1) + vacancies[take]
            expected[take] = (ex @ value[take]) / denom[:, None]
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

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
