# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa1.attention import (
    attention_tiles,
)


class TestSegmentSoftmax:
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
