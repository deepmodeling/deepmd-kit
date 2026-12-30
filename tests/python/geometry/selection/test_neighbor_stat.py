# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor statistics over complete sets, split batches and memory retries."""

from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from typing import (
    Any,
)

import array_api_compat
import array_api_strict
import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.neighbor_stat import (
    NeighborStat,
    NeighborStatOP,
    iter_neighbor_stat_batches,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
)
from deepmd.execution.neighbor.statistics import NeighborStat as DeviceStat

from .neighbor_batches import (
    SKEW_CELL,
    WIDE_IMAGE_CELL,
    make_data,
    make_periodic_counterexample,
)


@pytest.mark.parametrize(
    ("xp", "periodic", "mixed"),
    [
        (np, True, False),
        (array_api_strict, False, True),
        (array_api_strict, True, False),
    ],
)
def test_virtual_atoms_before_reduction(xp: Any, periodic: bool, mixed: bool) -> None:
    """A virtual atom overlapping a real atom cannot lower the pair minimum."""
    coord = xp.asarray([[0, 0, 0, 0, 0, 0, 1, 0, 0, 3, 0, 0]], dtype=xp.float64)
    atype = xp.asarray([[0, -1, 0, 1]], dtype=xp.int64)
    cell = xp.asarray(10 * np.eye(3).reshape(1, 9)) if periodic else None
    minimum, counts = NeighborStatOP(2, 1.1, mixed)(coord, atype, cell)
    for actual, source, expected in (
        (minimum, coord, [[1.0, np.inf, 1.0, 4.0]]),
        (counts, atype, [[1]] if mixed else [[1, 0]]),
    ):
        assert type(actual) is type(source)
        assert array_api_compat.device(actual) == array_api_compat.device(source)
        assert actual.dtype == source.dtype
        np.testing.assert_array_equal(np.asarray(actual), expected)


def test_periodic_bounds_are_shared_only_within_each_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last cell extends the first set's image range along one axis."""
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", "8")
    coord = np.zeros((9, 3))
    atype = np.zeros((9, 1), dtype=np.int32)
    wide = np.stack([SKEW_CELL] * 8 + [WIDE_IMAGE_CELL]).reshape(9, 9)
    narrow = np.tile(SKEW_CELL.reshape(1, 9), (9, 1))
    data = SimpleNamespace(
        iter_neighbor_sets=lambda: iter(
            ((coord, atype, wide, "wide"), (coord, atype, narrow, "narrow"))
        )
    )
    chunks = list(iter_neighbor_stat_batches(data, 1 / 64))
    np.testing.assert_array_equal(
        [chunk[4] for chunk in chunks], [[3, 1, 1], [3, 1, 1], [1, 1, 1], [1, 1, 1]]
    )
    stats = list(NeighborStat(2, 1 / 64).iterator(data))
    assert [minimum for _, minimum, _ in stats] == [1 / 64, 1, 1, 1]

    xp = array_api_strict
    positions, types, cell, _, bounds = chunks[0]
    minimum, counts = NeighborStatOP(1, 1 / 64, False)(
        xp.asarray(positions), xp.asarray(types), xp.asarray(cell), xp.asarray(bounds)
    )
    assert array_api_compat.array_namespace(minimum) is xp
    assert array_api_compat.device(minimum) == array_api_compat.device(
        xp.asarray(positions)
    )
    assert minimum.dtype == xp.float64
    assert float(minimum[0, 0]) == 1 / 64
    assert int(counts[0, 0]) == 0


def test_statistics_leave_the_training_cursor_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DP_NEIGHBOR_STAT_BATCH_SIZE", raising=False)
    data = make_data(tmp_path / "system")
    chunks = list(iter_neighbor_stat_batches(data, 3.0))
    assert [chunk[0].shape[0] for chunk in chunks] == [8, 3, 6]
    for coord, types, cell, path in data.iter_neighbor_sets():
        selected = [chunk for chunk in chunks if chunk[3] == path]
        for index, expected in enumerate((coord, types, cell)):
            np.testing.assert_array_equal(
                np.concatenate([chunk[index] for chunk in selected]), expected
            )

    def reject_batch() -> None:
        pytest.fail("Neighbor statistics consumed a training batch.")

    monkeypatch.setattr(data, "get_batch", reject_batch)
    minimum, counts = UpdateSel().get_nbor_stat(data, ["A", "B"], 1e-6)
    assert minimum == pytest.approx(0.03125, abs=1e-13, rel=1e-13)
    np.testing.assert_array_equal(counts, [0, 0])


@pytest.mark.parametrize("value", ["0", "1.5"])
def test_invalid_cap_fails_before_loading(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", value)
    with pytest.raises(ValueError, match="DP_NEIGHBOR_STAT_BATCH_SIZE"):
        list(iter_neighbor_stat_batches(SimpleNamespace(), 3.0))


@pytest.mark.parametrize(
    ("stat_type", "case", "reverse", "cap", "mixed", "expected"),
    [
        (NeighborStat, "skew", False, 1, True, [0]),
        (NeighborStat, "unwrapped", True, 8, False, [1, 2]),
        (DeviceStat, "unwrapped", False, 1, False, [1, 2]),
        (DeviceStat, "skew", True, 8, True, [0]),
    ],
)
def test_periodic_batch_extrema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stat_type: type[NeighborStat],
    case: str,
    reverse: bool,
    cap: int,
    mixed: bool,
    expected: list[int],
) -> None:
    data, rcut = make_periodic_counterexample(tmp_path / "system", case, reverse)
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", str(cap))
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "1000000")
    minimum, counts = stat_type(2, rcut, mixed).get_stat(data)
    assert minimum == 0.125
    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize(
    ("case", "cap", "expected"),
    [("skew", 8, [0, 0]), ("unwrapped", 100, [1, 2])],
)
def test_oom_retry_preserves_full_set_periodic_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    cap: int,
    expected: list[int],
) -> None:
    data, rcut = make_periodic_counterexample(tmp_path / "system", case)
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", str(cap))
    natoms = 1 if case == "skew" else 2
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(9 * natoms))
    stat = DeviceStat(2, rcut)
    execute = stat._execute
    attempted, successful = [], []

    def limited(
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray,
        nbuff: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        np.testing.assert_array_equal(nbuff, [3 if case == "skew" else 2, 1, 1])
        attempted.append(coord.shape[0])
        if coord.shape[0] > 2:
            raise torch.cuda.OutOfMemoryError("simulated allocation limit")
        result = execute(coord, atype, cell, nbuff)
        successful.append(coord.shape[0])
        return result

    monkeypatch.setattr(stat, "_execute", limited)
    minimum, counts = stat.get_stat(data)
    assert attempted[:3] == [min(cap, 9), 4, 2]
    assert sum(successful) == 9
    assert minimum == 0.125
    np.testing.assert_array_equal(counts, expected)


def test_atom_budget_reduces_extrema_from_different_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A low atom budget splits an otherwise complete set into single frames."""
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", "8")
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "3")
    xyz = np.zeros((2, 3, 3))
    xyz[:, :, 0] = [[0, 0.25, 4], [0, 4, 8]]
    dense = xyz.copy()
    dense[-1, :, 0] = [0, 1, 2]
    types = np.zeros((2, 3), dtype=np.int64)
    data = SimpleNamespace(
        iter_neighbor_sets=lambda: iter(
            ((xyz, types, None, "sparse"), (dense[1:], types[1:], None, "dense"))
        )
    )
    stat = DeviceStat(1, 1.5)
    execute = stat._execute
    calls = []

    def record(
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
        nbuff: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        calls.append(coord.shape[0])
        return execute(coord, atype, cell, nbuff)

    monkeypatch.setattr(stat, "_execute", record)
    minimum, maximum = stat.get_stat(data)
    assert calls == [1, 1, 1]
    assert minimum == 0.25
    np.testing.assert_array_equal(maximum, [2])
