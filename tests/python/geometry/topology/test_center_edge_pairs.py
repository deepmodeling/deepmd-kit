# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pairs of edges sharing a center."""

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    center_edge_pairs,
)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_center_edge_pairs(backend: str) -> None:
    """Compact pairs fill every column. Static pairs retain the full row width."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    cases = [
        (np.array([], dtype=np.int64), np.array([], dtype=bool), 3, None),
        (rng.integers(0, 5, size=23), rng.random(23) > 0.3, 5, None),
        (np.repeat([0, 1], 3), np.array([1, 0, 1, 1, 1, 1], dtype=bool), 2, 3),
    ]
    flags = ((True, True), (False, True), (True, False), (False, False))
    for centers, active, nodes, width in cases:
        for ordered, include_self in flags:
            options = (
                {}
                if ordered and include_self
                else {
                    "ordered": ordered,
                    "include_self": include_self,
                }
            )
            query, key, valid = center_edge_pairs(
                xp.asarray(centers),
                xp.asarray(active),
                nodes,
                static_nnei=width,
                **options,
            )
            expected = [
                (i, j)
                for i in np.flatnonzero(active)
                for j in np.flatnonzero(active)
                if centers[i] == centers[j]
                and (ordered or i <= j)
                and (include_self or i != j)
            ]
            size = len(expected) if width is None else nodes * width**2
            assert query.shape == key.shape == valid.shape == (size,)
            if width is None:
                assert valid.all()
            pairs = zip(query[valid].tolist(), key[valid].tolist(), strict=True)
            assert sorted(pairs) == expected
