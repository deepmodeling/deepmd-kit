# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact, lazy batch-progress restoration for directory and HDF5 sources."""

import copy
import json
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd import (
    sampling_rng,
)
from deepmd.data.array.columns import (
    SetRows,
)
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
    min_pair_dist_requirement,
)

from ....cases.data.columns import (
    write_system,
)

pytestmark = pytest.mark.usefixtures("preserve_data_rng")


def _write_system(
    root: Path,
    *,
    hdf5: bool = False,
    nsets: int = 1,
    copies: bool = False,
    offset: int = 0,
    nframes: int = 7,
) -> str:
    """Write uniquely identifiable frames with optional zero or repeated copies."""
    sets = []
    for index in range(nsets):
        size = nframes + index
        frame_ids = offset + index * 100 + np.arange(size)
        columns = {
            "coord": np.repeat(frame_ids[:, None], 6, axis=1),
            "box": np.tile(np.eye(3).reshape(1, 9), (size, 1)),
            "energy": frame_ids[:, None] * 10,
        }
        if copies:
            columns["numb_copy"] = (np.arange(size) % 4)[:, None]
        sets.append(columns)
    return write_system(
        root.with_suffix(".h5") if hdf5 else root,
        np.zeros(2, dtype=np.int32),
        sets,
        group="system" if hdf5 else "",
    )


def _assert_batch_equal(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for name in actual:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


@pytest.mark.parametrize(
    "hdf5,nsets,copies,consumed,batch_size",
    [
        (False, 1, False, 0, 2),
        (True, 1, True, 1, 2),
        (False, 3, False, 3, 2),
        (True, 3, False, 11, 2),
        (False, 3, True, 11, 2),
        (True, 3, True, 3, 2),
        (False, 1, False, 5, 1),
        (True, 1, True, 5, 1),
    ],
)
def test_reader_resume_multiple_rounds(
    tmp_path: Path, hdf5: bool, nsets: int, copies: bool, consumed: int, batch_size: int
) -> None:
    """Resume across set boundaries and within a decoded block."""
    path = _write_system(tmp_path / "data", hdf5=hdf5, nsets=nsets, copies=copies)
    original = DeepmdData(path)
    original.add_data_requirements([DataRequirementItem("energy", 1)])
    sampling_rng.seed(482)
    for _ in range(consumed):
        original.get_batch(batch_size)
    progress = original.state_dict()
    rng_state = sampling_rng.get_state()
    expected = [
        (original.get_batch(batch_size), sampling_rng.random()) for _ in range(17)
    ]

    for restored in (original, DeepmdData(path)):
        restored.load_state_dict(progress)
        if restored is not original:
            # Requirements can be installed after logical state restoration.
            restored.add_data_requirements([DataRequirementItem("energy", 1)])
        sampling_rng.set_state(rng_state)
        for batch, random_value in expected:
            _assert_batch_equal(restored.get_batch(batch_size), batch)
            assert sampling_rng.random() == random_value


@pytest.mark.parametrize("hdf5", [False, True], ids=["directory", "hdf5"])
def test_restore_is_lazy_and_invalidates_changed_requirements(
    tmp_path: Path, hdf5: bool
) -> None:
    path = _write_system(tmp_path / "data", hdf5=hdf5)
    data = DeepmdData(path)
    data.get_batch(2)
    progress = data.state_dict()
    original_order = data.get_test()["coord"].copy()
    before = sampling_rng.get_state()
    data.add_data_requirements([DataRequirementItem("energy", 1)])
    with (
        patch(
            "deepmd.data.array.reader.frame_count",
            side_effect=AssertionError("scanned set"),
        ),
        patch.object(SetRows, "read", side_effect=AssertionError("read data")),
    ):
        data.load_state_dict(progress)

    test = data.get_test()
    np.testing.assert_array_equal(test["coord"], original_order)
    assert sampling_rng.get_state() == before
    for batch in (data.get_batch(2), test):
        np.testing.assert_array_equal(batch["energy"][:, 0], batch["coord"][:, 0] * 10)


@pytest.mark.parametrize("extra_batches", [1, 5])
def test_in_process_restore_reuses_canonical_cache(
    tmp_path: Path, extra_batches: int
) -> None:
    """Display/statistics snapshots must not force another set decode."""
    path = _write_system(tmp_path / "data")
    data = DeepmdData(path)
    # Complete the three full batches, then start a second pass so the
    # reader can cache this small set within its measured memory budget.
    for _ in range(4):
        data.get_batch(2)
    state = data.state_dict()
    expected = data.get_batch(2)
    for _ in range(extra_batches):
        data.get_batch(2)
    with patch.object(SetRows, "read", side_effect=AssertionError("read data")):
        data.load_state_dict(state)
        _assert_batch_equal(data.get_batch(2), expected)


def test_in_process_restore_discards_other_set_cache(tmp_path):
    path = _write_system(tmp_path / "data", nsets=2)
    data = DeepmdData(path)
    data.get_batch(2)
    state = data.state_dict()
    expected = data.get_batch(2)
    for _ in range(2):
        data.get_batch(2)
    assert data.get_batch(2)["coord"][0, 0] >= 100
    data.load_state_dict(state)
    _assert_batch_equal(data.get_batch(2), expected)


def test_exhausted_set_is_not_decoded_on_resume(tmp_path):
    path = _write_system(tmp_path / "data", nsets=2)
    original = DeepmdData(path)
    for _ in range(3):
        original.get_batch(2)
    state = original.state_dict()
    restored = DeepmdData(path)
    restored.load_state_dict(state)
    with patch.object(restored, "_decode_rows", wraps=restored._decode_rows) as decode:
        batch = restored.get_batch(2)
    assert np.all(batch["coord"][:, 0] >= 100)
    assert [call.args[0].source.directory for call in decode.call_args_list] == [
        restored.dirs[1]
    ]


def test_numb_copy_does_not_compound_between_rounds(tmp_path):
    path = _write_system(tmp_path / "data", copies=True)
    data = DeepmdData(path)
    frame_ids = np.arange(7)
    expected_ids = np.repeat(frame_ids, frame_ids % 4)
    for _ in range(5):
        batch = data.get_batch(len(expected_ids))
        np.testing.assert_array_equal(np.sort(batch["coord"][:, 0]), expected_ids)


@pytest.mark.parametrize("copies", [False, True])
def test_batch_order_matches_canonical_shuffle(tmp_path, copies):
    """Index-only batching retains the established shuffle/RNG semantics."""
    path = _write_system(tmp_path / "data", nsets=3, copies=copies)
    data = DeepmdData(path)
    sampling_rng.seed(716)
    rng = np.random.RandomState(716)
    for index in range(6):
        source = index % 3
        rows = np.arange(7 + source)
        if copies:
            rows = np.repeat(rows, rows % 4)
        rng.shuffle(rows)
        # An oversized request preserves the short set boundary.
        batch = data.get_batch(1000)
        np.testing.assert_array_equal(batch["coord"][:, 0], source * 100 + rows)
        assert sampling_rng.random() == rng.random_sample()


@pytest.mark.parametrize("hdf5,batch_size", [(False, 2), (True, "mixed:3")])
def test_system_resume_random_choices(tmp_path, hdf5, batch_size):
    paths = [
        _write_system(
            tmp_path / f"data{index}",
            hdf5=hdf5,
            nsets=index + 1,
            copies=True,
            offset=index * 1000,
        )
        for index in range(2)
    ]
    original = DeepmdDataSystem(paths, batch_size, sys_probs=[0.3, 0.7])
    sampling_rng.seed(918)
    for _ in range(13):
        original.get_batch()
    progress = original.state_dict()
    rng_state = sampling_rng.get_state()
    expected = [original.get_batch() for _ in range(19)]
    restored = DeepmdDataSystem(paths, batch_size, sys_probs=[0.3, 0.7])
    with patch.object(SetRows, "read", side_effect=AssertionError("read data")):
        restored.load_state_dict(progress)
    sampling_rng.set_state(rng_state)
    for batch in expected:
        _assert_batch_equal(restored.get_batch(), batch)


@pytest.mark.parametrize("batch_size", [2, "mixed:3"])
def test_system_resume_restores_exact_probabilities_after_roundoff(
    tmp_path, batch_size
):
    paths = [
        _write_system(tmp_path / f"data{index}", offset=index * 1000)
        for index in range(2)
    ]
    # Put the first random draw exactly on a selection threshold. Even a
    # one-ULP probability difference then changes the selected system.
    sampling_rng.seed(1)
    threshold = float(sampling_rng.random())
    saved_probs = np.array([threshold, 1 - threshold])
    rounded_threshold = np.nextafter(threshold, np.inf)
    recomputed_probs = np.array([rounded_threshold, 1 - rounded_threshold])
    sampling_rng.seed(1)
    assert sampling_rng.choice(2, p=saved_probs) == 1
    sampling_rng.seed(1)
    assert sampling_rng.choice(2, p=recomputed_probs) == 0

    original = DeepmdDataSystem(paths, batch_size, sys_probs=saved_probs.tolist())
    state = original.state_dict()
    sampling_rng.seed(1)
    rng_state = sampling_rng.get_state()
    expected = [original.get_batch() for _ in range(20)]
    expected_rng_state = sampling_rng.get_state()

    restored = DeepmdDataSystem(paths, batch_size, sys_probs=recomputed_probs.tolist())
    with patch.object(SetRows, "read", side_effect=AssertionError("read data")):
        restored.load_state_dict(state)
    np.testing.assert_array_equal(restored.sys_probs, saved_probs)
    # The restored probabilities must not alias the caller's checkpoint.
    state["sys_probs"][0] = 0
    np.testing.assert_array_equal(restored.sys_probs, saved_probs)
    sampling_rng.set_state(rng_state)
    for batch in expected:
        _assert_batch_equal(restored.get_batch(), batch)
    assert sampling_rng.get_state() == expected_rng_state


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_system_resume_preserves_exactly_matching_probability_dtype(tmp_path, dtype):
    paths = [
        _write_system(tmp_path / f"data{index}", offset=index * 1000)
        for index in range(3)
    ]
    # Float32 thirds are valid for NumPy choice but their float64 sum is
    # outside its tighter float64 normalization tolerance.
    probabilities = list(np.full(3, 1 / 3, dtype=dtype))
    original = DeepmdDataSystem(paths, 2, sys_probs=probabilities)
    state = original.state_dict()
    sampling_rng.seed(193)
    rng_state = sampling_rng.get_state()
    expected = [original.get_batch() for _ in range(20)]

    restored = DeepmdDataSystem(paths, 2, sys_probs=probabilities)
    restored.load_state_dict(state)
    assert restored.sys_probs.dtype == dtype
    np.testing.assert_array_equal(restored.sys_probs, probabilities)
    sampling_rng.set_state(rng_state)
    for batch in expected:
        _assert_batch_equal(restored.get_batch(), batch)


@pytest.mark.parametrize(
    "saved_probs",
    [
        None,
        [0.5],
        [[0.3, 0.7]],
        [float("nan"), 0.7],
        [-0.3, 1.3],
        ["invalid", 0.7],
        [0.3 + 1e-8, 0.7 - 1e-8],
    ],
)
def test_invalid_system_probabilities_are_rejected_without_mutation(
    tmp_path, saved_probs
):
    paths = [_write_system(tmp_path / f"data{index}") for index in range(2)]
    data = DeepmdDataSystem(paths, 2, sys_probs=[0.3, 0.7])
    data.get_batch()
    initial = data.state_dict()
    invalid = copy.deepcopy(initial)
    invalid["sys_probs"] = saved_probs
    with pytest.raises(ValueError, match="probabilities"):
        data.load_state_dict(invalid)
    assert data.state_dict() == initial


@pytest.mark.parametrize("saved_zero", [False, True])
def test_system_probability_roundoff_does_not_change_excluded_systems(
    tmp_path, saved_zero
):
    paths = [_write_system(tmp_path / f"data{index}") for index in range(2)]
    positive = np.nextafter(0.0, 1.0)
    current_probs = [positive if saved_zero else 0.0, 1.0]
    data = DeepmdDataSystem(paths, 2, sys_probs=current_probs)
    initial = data.state_dict()
    invalid = copy.deepcopy(initial)
    invalid["sys_probs"] = [0.0 if saved_zero else positive, 1.0]
    with pytest.raises(ValueError, match="probabilities"):
        data.load_state_dict(invalid)
    assert data.state_dict() == initial


def test_system_probabilities_are_not_restored_before_source_validation(tmp_path):
    paths = [_write_system(tmp_path / f"data{index}") for index in range(2)]
    data = DeepmdDataSystem(paths, 2, sys_probs=[0.3, 0.7])
    initial = data.state_dict()
    invalid = copy.deepcopy(initial)
    invalid["sys_probs"][0] = np.nextafter(0.3, 1.0)
    invalid["systems"][-1]["version"] = 99
    with pytest.raises(ValueError):
        data.load_state_dict(invalid)
    assert data.state_dict() == initial


def test_checkpoint_is_compact_and_detached(tmp_path: Path) -> None:
    sizes = (10, 10000)
    lengths = []
    for nframes, name in zip(sizes, ("small", "large"), strict=True):
        data = DeepmdData(_write_system(tmp_path / name, nframes=nframes))
        sampling_rng.seed(17)
        data.get_batch(2)
        state = data.state_dict()
        assert state["set_size"] == nframes
        lengths.append(len(json.dumps(state)))

        original = state["shuffle_state"][1][0]
        state["shuffle_state"][1][0] ^= 1
        state["identity"]["prefix_sum"][0] = -1
        current = data.state_dict()
        assert current["identity"]["prefix_sum"][0] == nframes
        assert current["shuffle_state"][1][0] == original

    # Only the set size and its cumulative frame count gain decimal digits.
    extra_digits = len(str(sizes[1])) - len(str(sizes[0]))
    assert lengths[1] - lengths[0] <= 2 * extra_digits


@pytest.mark.parametrize(
    "change", ["source", "batch_size", "sys_probs", "order", "copies", "threshold"]
)
def test_incompatible_system_progress_is_rejected(tmp_path, change):
    paths = [_write_system(tmp_path / f"data{index}") for index in range(2)]
    original = DeepmdDataSystem(paths, 2, sys_probs=[0.3, 0.7])
    original.get_batch()
    state = original.state_dict()
    kwargs = {"batch_size": 2, "sys_probs": [0.3, 0.7]}
    if change == "source":
        paths[0] = _write_system(tmp_path / "other")
    elif change == "batch_size":
        kwargs["batch_size"] = 1
    elif change == "sys_probs":
        kwargs["sys_probs"] = [0.4, 0.6]
    elif change == "order":
        paths.reverse()
    elif change == "copies":
        np.save(Path(paths[0]) / "set.000/numb_copy.npy", [2, 0, 1, 1, 1, 1, 1])
    restored = DeepmdDataSystem(paths, **kwargs)
    if change == "threshold":
        threshold = min_pair_dist_requirement(0.5)
        assert threshold is not None
        restored.add_data_requirements([threshold])
    initial = restored.state_dict()
    with pytest.raises(ValueError):
        restored.load_state_dict(state)
    assert restored.state_dict() == initial


@pytest.mark.parametrize(
    "field,value",
    [("version", 99), ("iterator", -1), ("set_count", -1), ("shuffle_state", None)],
)
def test_invalid_reader_progress_is_rejected(tmp_path, field, value):
    path = _write_system(tmp_path / "data")
    data = DeepmdData(path)
    data.get_batch(2)
    initial = data.state_dict()
    invalid = copy.deepcopy(initial)
    invalid[field] = value
    with pytest.raises(ValueError):
        data.load_state_dict(invalid)
    assert data.state_dict() == initial
