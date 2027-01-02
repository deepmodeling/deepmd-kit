# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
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

from deepmd.data.reading.geometry import (
    GeometryWindow,
)
from deepmd.dpmodel.composition.evaluation.model import (
    BaseModel,
)
from deepmd.execution.geometry import statistics as neighbor_stat_mod
from deepmd.execution.geometry.statistics import NeighborStat as DeviceStat
from deepmd.execution.geometry.statistics import NeighborStatDP as NeighborStat
from deepmd.execution.geometry.statistics import (
    NeighborStatOP,
    iter_neighbor_stat_batches,
)
from deepmd.infer.analysis.neighbors import (
    neighbor_stat,
)
from deepmd.train.prepare.neighbors import (
    UpdateSel,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdDataSystem,
)
from deepmd.train.session.input import (
    normalize,
)
from tests.cases.sources.neighbor_batches import (
    write_neighbor_batches,
)


def make_data(path: Path) -> DeepmdDataSystem:
    """Two sets, mixed atom types, varying tilted cells, and a short tail."""
    write_neighbor_batches(path, pbc=True)
    return DeepmdDataSystem(
        systems=[str(path)],
        batch_size=1,
        type_map=["A", "B"],
    )


SKEW_CELL = np.array([[1, 0, 0], [2, 0.125, 0], [0, 0, 8]], dtype=np.float64)

WIDE_IMAGE_CELL = np.array([[1, 0, 0], [129, 1, 0], [0, 0, 8]], dtype=np.float64)


def make_periodic_counterexample(
    path: Path, case: str, reverse: bool = False
) -> tuple[DeepmdDataSystem, float]:
    """Nine frames with different periodic extrema across batch boundaries.

    In the skew case, image (-2, 1, 0) of SKEW_CELL has length 1/8,
    outside rcut. In the unwrapped case, image (-2, 0, 0) brings the
    second type-0 atom to distance 1/8, inside rcut. The last frame
    supplies the maximum type-1 count independently of the first eight.
    """
    if case == "skew":
        rcut = 1 / 64
        coord = np.zeros((9, 1, 3))
        cell = np.stack([SKEW_CELL] * 8 + [WIDE_IMAGE_CELL])
        atype = np.zeros((9, 1), dtype=np.int32)
    else:
        assert case == "unwrapped"
        rcut = 0.25
        coord = np.tile(np.array([[0.0, 0.0, 0.0], [8.125, 0.0, 0.0]]), (9, 1, 1))
        coord[-1] = [[0, 0, 0], [0, 2, 0]]
        cell = np.tile(np.eye(3) * 4, (9, 1, 1))
        cell[-1] = np.diag([0.125, 4, 4])
        atype = np.zeros((9, 2), dtype=np.int32)
        atype[-1] = 1
    if reverse:
        coord, cell, atype = coord[::-1], cell[::-1], atype[::-1]
    path.mkdir()
    (path / "type.raw").write_text(" ".join(["0"] * atype.shape[1]) + "\n")
    (path / "type_map.raw").write_text("A B\n")
    subset = path / "set.000"
    subset.mkdir()
    np.save(subset / "coord.npy", coord.reshape(9, -1))
    np.save(subset / "box.npy", cell.reshape(9, 9))
    np.save(subset / "real_atom_types.npy", atype)
    return DeepmdDataSystem(
        systems=[str(path)],
        batch_size=1,
        type_map=["A", "B"],
    ), rcut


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


def test_statistics_leave_the_training_cursor_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DP_NEIGHBOR_STAT_BATCH_SIZE", raising=False)
    data = make_data(tmp_path / "system")
    chunks = list(iter_neighbor_stat_batches(data))
    assert [chunk[0].shape[0] for chunk in chunks] == [8, 3, 6]
    for window in data.iter_neighbor_sets():
        selected = [chunk for chunk in chunks if chunk.path == window.path]
        for index, expected in enumerate(window[:3]):
            np.testing.assert_array_equal(
                np.concatenate([chunk[index] for chunk in selected]), expected
            )

    def reject_batch() -> None:
        pytest.fail("Neighbor statistics consumed a training batch.")

    monkeypatch.setattr(data, "get_batch", reject_batch)
    minimum, counts = NeighborStat.measure(data, ["A", "B"], 1e-6)
    assert minimum == pytest.approx(0.03125, abs=1e-13, rel=1e-13)
    np.testing.assert_array_equal(counts, [0, 0])


@pytest.mark.parametrize("value", ["0", "1.5"])
def test_invalid_cap_fails_before_loading(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", value)
    with pytest.raises(ValueError, match="DP_NEIGHBOR_STAT_BATCH_SIZE"):
        list(iter_neighbor_stat_batches(SimpleNamespace()))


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
def test_oom_retry_preserves_periodic_extrema(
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
    ) -> tuple[np.ndarray, np.ndarray]:
        attempted.append(coord.shape[0])
        if coord.shape[0] > 2:
            raise torch.cuda.OutOfMemoryError("simulated allocation limit")
        result = execute(coord, atype, cell)
        successful.append(coord.shape[0])
        return result

    monkeypatch.setattr(stat, "_execute", limited)
    minimum, counts = stat.get_stat(data)
    assert max(attempted) > 2 and max(successful) <= 2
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
            (
                GeometryWindow(xyz, types, None, "sparse", np.arange(2)),
                GeometryWindow(dense[1:], types[1:], None, "dense", np.array([1])),
            )
        )
    )
    stat = DeviceStat(1, 1.5)
    execute = stat._execute
    calls = []

    def record(
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        calls.append(coord.shape[0])
        return execute(coord, atype, cell)

    monkeypatch.setattr(stat, "_execute", record)
    minimum, maximum = stat.get_stat(data)
    assert calls == [1, 1, 1]
    assert minimum == 0.25
    np.testing.assert_array_equal(maximum, [2])


@pytest.mark.parametrize("stat_type", [NeighborStat, DeviceStat])
def test_skew_cell_and_unwrapped_single_frames(stat_type: type[NeighborStat]) -> None:
    """Single skewed or unwrapped frames give exact minimum distances and counts."""

    def single_frame(coords: np.ndarray, cell: np.ndarray) -> SimpleNamespace:
        types = np.zeros((1, coords.shape[1]), dtype=np.int64)
        return SimpleNamespace(
            get_ntypes=lambda: 1,
            iter_neighbor_sets=lambda: iter(
                [GeometryWindow(coords, types, cell[None], "single", np.array([0]))]
            ),
        )

    # SKEW_CELL has shortest periodic image [-2, 1, 0] @ SKEW_CELL = [0, 0.125, 0].
    skew_data = single_frame(np.zeros((1, 1, 3)), SKEW_CELL)
    assert stat_type.minimum_distance(skew_data) == pytest.approx(0.125)
    d_small, c_small = stat_type.measure(skew_data, None, 1 / 64)
    assert d_small == pytest.approx(0.125)
    np.testing.assert_array_equal(c_small, [0])
    d_quarter, c_quarter = stat_type.measure(skew_data, None, 0.25)
    assert d_quarter == pytest.approx(0.125)
    np.testing.assert_array_equal(c_quarter, [2])
    d_wide, c_wide = stat_type.measure(skew_data, None, 0.26)
    assert d_wide == pytest.approx(0.125)
    np.testing.assert_array_equal(c_wide, [4])

    # Unwrapped coordinates across multiple cells match their wrapped counterparts.
    cubic = np.eye(3) * 4.0
    for x1 in (8.125, -7.875, 0.125):
        coords = np.array([[[0.0, 0.0, 0.0], [x1, 0.0, 0.0]]])
        data = single_frame(coords, cubic)
        assert stat_type.minimum_distance(data) == pytest.approx(0.125)
        dist, counts = stat_type.measure(data, None, 0.25)
        assert dist == pytest.approx(0.125)
        np.testing.assert_array_equal(counts, [1])

    # Invalid cells and real atoms must not disappear in the minimum reduction.
    with pytest.raises(ValueError, match="Non-finite cell in single"):
        stat_type.minimum_distance(single_frame(coords, cubic * np.nan))
    with pytest.raises(ValueError, match="Singular cell in single, frame 0"):
        stat_type.minimum_distance(single_frame(coords, cubic[[0, 0, 2]]))
    with pytest.raises(ValueError, match="Non-finite atom coordinates in single"):
        stat_type.minimum_distance(single_frame(coords * np.nan, cubic))

    # Distinct unwrapped coordinates landing on the same periodic site overlap.
    overlap = single_frame(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]]), cubic)
    with pytest.raises(RuntimeError, match="overlapping"):
        stat_type.minimum_distance(overlap)


@pytest.mark.parametrize("xp", [np, torch, array_api_strict])
def test_nonorthogonal_voronoi_refinement_and_blocking(
    monkeypatch: pytest.MonkeyPatch, xp: Any
) -> None:
    """Non-orthogonal refinement and center-row blocking preserve Array API outputs."""
    # Triclinic nearest image beyond the fractional cube.
    triclinic = np.array([[2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 6.0]])
    coords_t = (np.array([[0.0, 0.0, 0.0], [0.48, 0.2, 0.0]]) @ triclinic)[None]
    expected_t = float(
        np.sum(
            (coords_t[0, 1] - coords_t[0, 0] + np.array([-1, 0, 0]) @ triclinic) ** 2
        )
    )
    c_t = xp.asarray(coords_t, dtype=xp.float64)
    min_rr2, counts = NeighborStatOP(1, 0.1, False)(
        c_t,
        xp.asarray([[0, 0]], dtype=xp.int64),
        xp.asarray(triclinic[None], dtype=xp.float64),
    )
    assert type(min_rr2) is type(c_t)
    assert array_api_compat.array_namespace(
        min_rr2
    ) is array_api_compat.array_namespace(c_t)
    np.testing.assert_allclose(
        np.asarray(min_rr2), [[expected_t, expected_t]], rtol=1e-12
    )
    np.testing.assert_array_equal(np.asarray(counts), [[0]])

    # 3D Minkowski-reduced cell where wrapped coordinates require shift (+2, 0, 0)
    # to reach the true closest pair (strictly shorter than both [-1, 1]^3 and ||b0||).
    gram = np.array([[1.0, 0.49, 0.49], [0.49, 1.3, -0.14], [0.49, -0.14, 2.5]])
    cell_2 = np.linalg.cholesky(gram)
    u = np.array([1.0039, -0.5527, -0.4757])
    p0 = np.array([0.998, 0.7, 0.7])
    p1 = p0 + (u - np.array([2.0, 0.0, 0.0]))
    coords_2 = (np.vstack([p0, p1]) @ cell_2)[None]
    expected_2 = float(u @ gram @ u)
    c_2 = xp.asarray(coords_2, dtype=xp.float64)
    min_2, counts_2 = NeighborStatOP(1, 0.1, False)(
        c_2,
        xp.asarray([[0, 0]], dtype=xp.int64),
        xp.asarray(cell_2[None], dtype=xp.float64),
    )
    assert type(min_2) is type(c_2)
    assert array_api_compat.array_namespace(min_2) is array_api_compat.array_namespace(
        c_2
    )
    np.testing.assert_allclose(
        np.asarray(min_2), [[expected_2, expected_2]], rtol=1e-12
    )
    np.testing.assert_array_equal(np.asarray(counts_2), [[0]])

    # Bounded center-row blocks match unblocked evaluation on mixed periodic frames.
    rng = np.random.default_rng(19)
    coords_b = rng.uniform(-6.0, 12.0, size=(2, 6, 3))
    types_b = np.array([[0, 1, -1, 0, 1, 0], [1, 0, 0, -1, 1, 1]], dtype=np.int64)
    cells_b = np.stack([triclinic, SKEW_CELL])
    op = NeighborStatOP(2, 1.2, False)
    ref_d, ref_c = op(
        xp.asarray(coords_b, dtype=xp.float64),
        xp.asarray(types_b, dtype=xp.int64),
        xp.asarray(cells_b, dtype=xp.float64),
    )
    monkeypatch.setattr(neighbor_stat_mod, "_MAX_STAT_PAIR_ELEMENTS", 16)
    blk_d, blk_c = op(
        xp.asarray(coords_b, dtype=xp.float64),
        xp.asarray(types_b, dtype=xp.int64),
        xp.asarray(cells_b, dtype=xp.float64),
    )
    np.testing.assert_allclose(np.asarray(blk_d), np.asarray(ref_d), rtol=1e-13)
    np.testing.assert_array_equal(np.asarray(blk_c), np.asarray(ref_c))


@pytest.mark.parametrize(
    "descriptor",
    [
        {"type": "dpa4", "sel": "auto"},
        {"type": "dpa4", "sel": "auto:1.5"},
        {"type": "dpa4", "sel": [16, 32]},
        {"type": "dpa4", "sel": 64},
        {"type": "dpa4c", "sel": "auto"},
        {"type": "dpa4c"},
    ],
)
def test_dpa4_and_dpa4c_never_trigger_neighbor_stat_scan(
    descriptor: dict[str, Any],
) -> None:
    """Explicit and implicit full neighborhoods leave the data source unopened."""

    def forbid_scan() -> Any:
        pytest.fail("Full-neighborhood descriptor opened the training data.")

    selector = UpdateSel(forbid_scan, ["O", "H"])
    model = normalize(
        {
            "model": {
                "type_map": ["O", "H"],
                "descriptor": descriptor,
                "fitting_net": {},
            },
            "learning_rate": {"start_lr": 0.001, "decay_steps": 10},
            "loss": {},
            "training": {"numb_steps": 1, "training_data": {"systems": ["unused"]}},
        }
    )["model"]
    before = copy.deepcopy(model)
    resolved = BaseModel.resolve_selection(model, selector)
    assert selector.min_nbor_dist is None
    assert model == before == resolved
    if "sel" in descriptor:
        assert resolved["descriptor"]["sel"] == descriptor["sel"]
    else:
        assert "sel" not in resolved["descriptor"]


def test_device_stat_preserves_float64_geometry_and_endianness() -> None:
    """Device neighbor statistics retain float64 wrapping and normalize byte order."""
    coord = np.array([[[0.0, 0.0, 0.0], [4_000_000.125, 0.0, 0.0]]], dtype=">f8")
    atype = np.array([[0, 0]], dtype=">i8")
    cell = np.array([np.diag([4.0, 4.0, 4.0]).reshape(-1)], dtype=">f8")
    ref_d2, ref_counts = NeighborStat(ntypes=1, rcut=2.0).op(
        coord.astype(np.float64), atype.astype(np.int64), cell.astype(np.float64)
    )
    got_d2, got_counts = DeviceStat(ntypes=1, rcut=2.0)._execute(coord, atype, cell)
    assert float(np.sqrt(got_d2.min())) == pytest.approx(0.125, abs=1e-12)
    np.testing.assert_allclose(got_d2, ref_d2, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(got_counts, ref_counts)


def test_periodic_image_counts_with_absent_type(tmp_path: Path) -> None:
    """Only the real atom contributes periodic self images to the simple cubic cell."""
    frame = tmp_path / "set.000"
    frame.mkdir()
    (tmp_path / "type.raw").write_text("0 0\n")
    (tmp_path / "type_map.raw").write_text("H\nO\n")
    np.save(frame / "coord.npy", np.zeros((1, 6)))
    np.save(frame / "box.npy", np.eye(3).reshape(1, 9))
    np.save(frame / "real_atom_types.npy", [[0, -1]])
    shells = np.mgrid[-4:5, -4:5, -4:5]
    squared = np.sum(shells**2, axis=0)
    for rcut, mixed in ((0.5, True), (1.001, False), (4.001, False)):
        minimum, counts = neighbor_stat(
            system=str(tmp_path), rcut=rcut, type_map=["H", "O"], mixed_type=mixed
        )
        assert minimum == 1.0
        total = np.count_nonzero((squared > 0) & (squared < rcut**2))
        np.testing.assert_array_equal(counts, [total] if mixed else [total, 0])
