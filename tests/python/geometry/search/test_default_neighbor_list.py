# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distance and image order for bounded dense and spatial searches."""

from typing import (
    Any,
)

import array_api_compat
import array_api_strict
import numpy as np
import pytest
import torch

import deepmd.execution.search.dense as default_nlist
from deepmd.dpmodel.neighbor.local import bins as search
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.selection import (
    format_nlist,
)
from deepmd.execution.search.dense import (
    build_neighbor_list,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)


def _arrays(array: np.ndarray, backend: str) -> Any:
    if backend == "strict":
        return array_api_strict.asarray(array)
    if backend == "numpy":
        return array
    return torch.as_tensor(array, device=backend)


@pytest.mark.parametrize(
    ("backend", "periodic"),
    [
        pytest.param("numpy", False, marks=pytest.mark.cpu_ci),
        pytest.param("numpy", True, marks=pytest.mark.cpu_ci),
        pytest.param("strict", False, marks=pytest.mark.cpu_ci),
        pytest.param("strict", True, marks=pytest.mark.cpu_ci),
        pytest.param("cpu", False, marks=pytest.mark.cpu_ci),
        pytest.param("cpu", True, marks=pytest.mark.cpu_ci),
        pytest.param(
            "cuda",
            True,
            marks=(
                pytest.mark.cuda_ci,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA is required"
                ),
            ),
        ),
    ],
)
def test_cell_list_matches_dense(
    monkeypatch: pytest.MonkeyPatch, backend: str, periodic: bool
) -> None:
    """Check compact image shells and the unpadded and padded ranking algorithms."""
    nloc = 64
    if periodic:
        rng = np.random.default_rng(20260721)
        box = np.asarray(
            [
                [[9.0, 0, 0], [0.8, 8.5, 0], [0.3, 0.6, 9.5]],
                [[8.5, 0, 0], [-0.5, 9.2, 0], [0.4, -0.2, 8.8]],
            ],
            dtype=np.float32,
        )
        coord = rng.random((2, nloc, 3), dtype=np.float32) @ box
        atype = rng.integers(0, 2, size=(2, nloc), dtype=np.int64)
        coord, atype, _ = extend_coord_with_ghosts(coord, atype, box, 3.2)
        for name in ("NUMPY_CPU", "TORCH_CPU", "TORCH_CUDA"):
            monkeypatch.setattr(search, f"_{name}_PERIODIC_COMPACTION_THRESHOLD", 0)
        rcut = 3.2
    else:
        # The virtual outlier and the entirely padded frame must not enlarge
        # the spatial grid. The nearest two atoms are exactly at the cutoff.
        nloc, rcut = 4, 1.0
        coord = np.array(
            [
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [1e12, -1e12, 1e12]],
                [[1e12, 0, 0], [0, -1e12, 0], [0, 0, 1e12], [-1e12, 0, 0]],
            ],
            dtype=np.float64,
        )
        atype = np.array([[0, 1, 0, -1], [-1, -1, -1, -1]])
    reference = build_neighbor_list(
        coord, atype, nloc, rcut, [32], distinguish_types=False
    )
    positions = _arrays(coord, backend)
    pairs = search.cell_candidates(positions, _arrays(atype, backend), nloc, rcut)
    actual = default_nlist._binned_rows(pairs, atype.shape[0], nloc, 32)
    assert array_api_compat.device(actual) == array_api_compat.device(positions)
    np.testing.assert_array_equal(to_numpy_array(actual), reference)


@pytest.mark.cpu_ci
@pytest.mark.parametrize("backend", ["numpy", "cpu"])
def test_periodic_tie_at_the_mixed_limit(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """An excluded first neighbor leaves a gap before two equal-distance images."""
    coord = _arrays(np.array([[[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]]]), backend)
    types = _arrays(np.array([[0, 1, 0]]), backend)
    box = _arrays(2.0 * np.eye(3)[None], backend)
    if backend == "cpu":
        coord.requires_grad_()
    provider = default_nlist.DefaultNeighborList()
    pairs = PairExclusions(2, [(0, 1)])
    monkeypatch.setattr(search, "supports_cell_list", lambda *args, **kwargs: False)
    dense = provider.build(coord, types, box, 1.0, [2], pair_excl=pairs)
    monkeypatch.setattr(search, "supports_cell_list", lambda *args, **kwargs: True)
    cell = provider.build(coord, types, box, 1.0, [2], pair_excl=pairs)
    for expected, actual in zip(dense, cell, strict=True):
        np.testing.assert_array_equal(to_numpy_array(actual), to_numpy_array(expected))
    np.testing.assert_array_equal(to_numpy_array(cell[2])[0, 0], [-1, 2])
    graph = build_bounded_graph(
        coord, types, box, 1.0, 2, edge_dtype=coord.dtype, pair_excl=pairs
    )
    np.testing.assert_array_equal(to_numpy_array(graph.edge_vec)[:2, 0], [0.5, 1])
    np.testing.assert_array_equal(to_numpy_array(graph.edge_mask)[:2], [False, True])
    if backend == "cpu":
        gradient = torch.autograd.grad(graph.edge_vec[1, 0], coord)[0]
        torch.testing.assert_close(gradient[0, :, 0], coord.new_tensor([-1, 0, 1]))
        assert all(isinstance(field, torch.Tensor) for field in cell)
        assert torch.autograd.grad(cell[0].sum(), coord)[0].any()


@pytest.mark.cpu_ci
def test_padded_selection_orders_rows_and_pads() -> None:
    """Row-wise selection preserves distance/index order and empty slots."""
    center = np.asarray([0, 0, 0, 1, 1], dtype=np.int64)
    neighbor = np.asarray([3, 2, 1, 4, 0], dtype=np.int64)
    distance = np.asarray([1.0, 1.0, 0.5, 2.0, 1.0], dtype=np.float64)
    result = default_nlist._select_nearest_padded(
        center, neighbor, distance, ncenters=3, nsel=4
    )
    np.testing.assert_array_equal(
        result,
        np.asarray(
            [[1, 2, 3, -1], [0, 4, -1, -1], [-1, -1, -1, -1]],
            dtype=np.int64,
        ),
    )


@pytest.mark.cpu_ci
def test_padded_selection_rejects_excessive_imbalance() -> None:
    """A single wide row falls back before allocating a mostly empty matrix."""
    center = np.asarray([0] * 9 + [1], dtype=np.int64)
    neighbor = np.arange(10, dtype=np.int64)
    distance = np.arange(10, dtype=np.float64)
    assert (
        default_nlist._select_nearest_padded(
            center, neighbor, distance, ncenters=10, nsel=4
        )
        is None
    )


@pytest.mark.cpu_ci
@pytest.mark.parametrize("backend", ["numpy", "strict", "cpu"])
def test_translated_virtual_neighbor_and_empty_slots(backend: str) -> None:
    """At 2**26 in float32, adding twice the cutoff leaves coordinates unchanged."""
    coord = _arrays(np.full((1, 3, 3), 2**26, dtype=np.float32), backend)
    atype = _arrays(np.array([[0, -1, 0]]), backend)
    rows = build_neighbor_list(coord, atype, 3, 1.0, [4], distinguish_types=False)
    expected = [[[2, -1, -1, -1], [-1, -1, -1, -1], [0, -1, -1, -1]]]
    np.testing.assert_array_equal(to_numpy_array(rows), expected)
    formatted = format_nlist(coord, rows[..., :1], 4, 1.0, extra_nlist_sort=True)
    np.testing.assert_array_equal(to_numpy_array(formatted), expected)
