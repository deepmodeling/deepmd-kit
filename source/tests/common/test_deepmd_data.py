# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import (
    Path,
)

import h5py
import numpy as np
import pytest

from deepmd.data.distance import (
    compute_min_pair_margin_single,
    pair_half_thresholds,
)
from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.utils import random as dp_random


def test_cached_numpy_set_applies_copy_weights_once(tmp_path: Path) -> None:
    np.savetxt(tmp_path / "type.raw", [0], fmt="%d")
    set_path = tmp_path / "set.000"
    set_path.mkdir()
    np.save(set_path / "coord.npy", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    np.save(set_path / "box.npy", np.tile(np.eye(3).reshape(1, 9), (2, 1)))
    np.save(set_path / "numb_copy.npy", [2, 1])
    empty = tmp_path / "set.001"
    empty.mkdir()
    np.save(empty / "coord.npy", [[2.0, 0.0, 0.0]])
    np.save(empty / "box.npy", np.eye(3).reshape(1, 9))
    np.save(empty / "numb_copy.npy", [0])
    data = DeepmdData(str(tmp_path))

    assert data.get_mean_batch_nframes(8) == 3
    for _ in range(3):
        batch = data.get_batch(8)
        np.testing.assert_array_equal(np.sort(batch["coord"][:, 0]), [0, 0, 1])


@pytest.mark.parametrize("hdf5", [False, True])
def test_shuffled_test_labels_follow_source_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hdf5: bool
) -> None:
    """Copy weights, shuffling and truncation apply equally to every label."""
    arrays = {"type.raw": np.array([1, 0])}
    matrices = np.arange(4 * 36).reshape(4, 6, 6)
    for index in range(3):
        prefix = f"set.{index:03d}/"
        frames = np.arange(2 * index, 2 * index + 2)
        arrays[prefix + "coord.npy"] = np.repeat(frames[:, None], 6, axis=1)
        arrays[prefix + "box.npy"] = np.tile(np.eye(3).reshape(1, 9), (2, 1))
        arrays[prefix + "atomic_volume.npy"] = frames
        arrays[prefix + "atom_atomic_volume.npy"] = np.stack((frames, -frames), axis=1)
        if index != 1:
            arrays[prefix + "force.npy"] = arrays[prefix + "coord.npy"] + 1
            arrays[prefix + "atomic_pref.npy"] = np.stack((frames, frames + 1), axis=1)
            arrays[prefix + "fparam.npy"] = np.full((2, 2), index)
        if index != 2:
            arrays[prefix + "hessian.npy"] = matrices[frames]
    arrays["set.000/numb_copy.npy"] = np.array([1, 2])
    path = tmp_path
    if hdf5:
        path = tmp_path / "system.h5"
        with h5py.File(path, "w") as handle:
            for name, array in arrays.items():
                handle[name] = array
    else:
        for name, array in arrays.items():
            target = path / name
            target.parent.mkdir(exist_ok=True)
            if name.endswith(".raw"):
                np.savetxt(target, array, fmt="%d")
            else:
                np.save(target, array)

    monkeypatch.setattr(dp_random, "shuffle", np.random.RandomState(1).shuffle)
    data = DeepmdData(str(path), shuffle_test=True)
    data.add("atomic_volume", 1, must=True)
    data.add("atom_atomic_volume", 1, atomic=True, must=True)
    data.add("force", 3, atomic=True)
    data.add("atom_pref", 1, atomic=True, repeat=3, default=1)
    data.add("fparam", 2, default=[3, 4], source_policy="default")
    data.add("hessian", 1, special_shape="hessian")
    order = np.random.RandomState(1).permutation([0, 1, 1, 2, 3, 4, 5])[:6]
    axes = [3, 4, 5, 0, 1, 2]
    labelled = order // 2 != 1
    expected = np.stack((order + 1, order), axis=1)
    expected[~labelled] = 1
    np.testing.assert_array_equal(data.avg("force"), [3.5, 3.5, 3.5])
    dense = data.get_test(ntests=len(order))
    np.testing.assert_array_equal(dense["atomic_volume"][:, 0], order)
    np.testing.assert_array_equal(
        dense["atom_atomic_volume"], np.stack((-order, order), axis=1)
    )
    np.testing.assert_array_equal(dense["find_force"], labelled)
    np.testing.assert_array_equal(dense["find_atom_pref"], labelled)
    np.testing.assert_array_equal(dense["atom_pref"], np.repeat(expected, 3, axis=1))
    assert dense["find_fparam"] == 1.0
    np.testing.assert_array_equal(dense["fparam"][~labelled], [[3, 4], [3, 4]])
    for source, values in ((0, [1, 0]), (2, [1, 1])):
        frame = data.get_item_torch(source)
        np.testing.assert_array_equal(
            frame["atom_pref"], np.repeat(values, 3).reshape(2, 3)
        )
    for budget in (36, 1_000_000):
        chunks = list(data.iter_test(chunk_atoms=budget, numb_test=6))
        np.testing.assert_array_equal(
            np.concatenate([chunk["coord"][:, 0] for chunk in chunks]), order
        )
        for chunk in chunks:
            ids = chunk["coord"][:, 0].astype(int)
            np.testing.assert_array_equal(chunk["find_force"], ids // 2 != 1)
            np.testing.assert_array_equal(chunk["find_hessian"], ids < 4)
            if chunk["find_hessian"]:
                assert len(ids) * 36 <= budget
                np.testing.assert_array_equal(
                    chunk["hessian"].reshape(-1, 6, 6),
                    matrices[ids][:, axes][:, :, axes],
                )
            else:
                assert "hessian" not in chunk


def test_hessian_frame_count_before_slicing(tmp_path: Path) -> None:
    """A selected prefix still belongs to a complete set of paired labels."""
    (tmp_path / "type.raw").write_text("0\n1\n")
    (tmp_path / "nopbc").touch()
    folder = tmp_path / "set.000"
    folder.mkdir()
    np.save(folder / "coord.npy", np.zeros((2, 6)))
    np.save(folder / "hessian.npy", np.zeros((3, 6, 6)))
    data = DeepmdData(str(tmp_path), shuffle_test=False)
    data.add("hessian", 1, special_shape="hessian")
    with pytest.raises(ValueError, match="expected 2 frames"):
        next(data.iter_test(chunk_atoms=36, numb_test=1))


@pytest.mark.parametrize("hdf5", [False, True])
def test_uniform_numpy_counts_undersized_sets(tmp_path: Path, hdf5: bool) -> None:
    paths = []
    container = tmp_path / "systems.h5"
    for index, sizes in enumerate(((1, 5), (2, 8))):
        root = tmp_path / f"system_{index}"
        root.mkdir()
        np.savetxt(root / "type.raw", [0], fmt="%d")
        for set_index, size in enumerate(sizes):
            set_path = root / f"set.{set_index:03d}"
            set_path.mkdir()
            np.save(set_path / "coord.npy", np.full((size, 3), index, dtype=np.float64))
            np.save(set_path / "box.npy", np.tile(np.eye(3).reshape(1, 9), (size, 1)))
        paths.append(str(root))
        if hdf5:
            with h5py.File(container, "a") as handle:
                group = handle.create_group(root.name)
                group.create_dataset("type.raw", data=[0])
                for file in root.rglob("*.npy"):
                    group.create_dataset(
                        str(file.relative_to(root)), data=np.load(file)
                    )
            paths[-1] = f"{container}#/{root.name}"
    data = DeepmdDataSystem(paths, [3, 5], 1, auto_prob_style="prob_uniform")
    means = [
        np.mean([data.get_batch(sys_idx=index)["coord"].shape[0] for _ in range(4)])
        for index in range(2)
    ]
    np.testing.assert_allclose(means, [2, 3.5])
    np.testing.assert_allclose(data.sys_probs * means, [14 / 11, 14 / 11])
    data = DeepmdDataSystem(paths, "mixed:4", 1, auto_prob_style="prob_uniform")
    np.testing.assert_allclose(data.sys_probs, [0.5, 0.5])
    assert data.uniform_sampling_mass == 0.5
    assert data.get_batch()["coord"].shape[0] == 4


class TestDeepmdDataTypeMap(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.set_dir = self.root / "set.000"
        self.set_dir.mkdir()

        # minimal required dataset
        atom_types = np.array([0, 1, 0, 1], dtype=np.int32)
        np.savetxt(self.root / "type.raw", atom_types, fmt="%d")
        np.savetxt(
            self.root / "type_map.raw",
            np.array(["O", "H", "Si"], dtype=object),
            fmt="%s",
        )

        coord = np.zeros((1, atom_types.size * 3), dtype=np.float32)
        box = np.eye(3, dtype=np.float32).reshape(1, 9)
        np.save(self.set_dir / "coord.npy", coord)
        np.save(self.set_dir / "box.npy", box)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_remap_with_unused_types(self) -> None:
        data = DeepmdData(str(self.root), type_map=["H", "O", "Si"])

        expected_atom_types = np.array([1, 0, 1, 0], dtype=np.int32)
        np.testing.assert_array_equal(data.atom_type, expected_atom_types)
        self.assertEqual(data.type_map, ["H", "O", "Si"])

        loaded = data._load_set(self.set_dir)
        expected_sorted = expected_atom_types[data.idx_map]
        np.testing.assert_array_equal(loaded["type"], np.tile(expected_sorted, (1, 1)))

    def test_pair_margin_without_dataset_type_map(self) -> None:
        """A model map sizes the margin table without naming the dataset types."""
        (self.root / "type_map.raw").unlink()
        coord = np.array(
            [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
        )
        box = 6.0 * np.eye(3)
        np.save(self.set_dir / "coord.npy", coord.reshape(1, -1))
        np.save(self.set_dir / "box.npy", box.reshape(1, 9))
        data = DeepmdData(str(self.root), type_map=["O", "H", "Si"])
        data.add("pair_margin", 1, default=0.5)
        expected = compute_min_pair_margin_single(
            coord,
            box,
            np.array([0, 1, 0, 1]),
            pair_half_thresholds(0.5, 3),
            screened=True,
        )
        for loaded in (data.get_single_frame(0, num_worker=1), data.get_batch(1)):
            self.assertEqual(float(loaded["find_pair_margin"]), 1.0)
            np.testing.assert_allclose(loaded["pair_margin"], expected)
        np.testing.assert_allclose(expected, 0.4 / 0.5)
        self.assertIsNone(data.get_type_map())
        self.assertEqual(data.get_ntypes(), 2)
        np.testing.assert_array_equal(data.atom_type, [0, 1, 0, 1])

    def test_pair_margin_covers_model_types_of_mixed_data(self) -> None:
        """Mixed-type data without names keeps its margin table at the model size.

        The stored ``type.raw`` of mixed-type data holds one placeholder type,
        while both frame and batch reads use the real per-frame type indices.
        """
        (self.root / "type_map.raw").unlink()
        np.savetxt(self.root / "type.raw", np.zeros(4, dtype=np.int32), fmt="%d")
        coord = np.array(
            [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
        )
        np.save(self.set_dir / "coord.npy", coord.reshape(1, -1))
        np.save(self.set_dir / "box.npy", (6.0 * np.eye(3)).reshape(1, 9))
        np.save(self.set_dir / "real_atom_types.npy", [[0, -1, 2, 1]])
        np.save(self.set_dir / "real_atom_numbs.npy", [[1, 1, 1]])
        data = DeepmdData(str(self.root), type_map=["O", "H", "Si"])
        data.add("pair_margin", 1, default=0.5)
        self.assertEqual(data.get_ntypes(), 3)
        for loaded in (data.get_single_frame(0, num_worker=1), data.get_batch(1)):
            np.testing.assert_allclose(loaded["pair_margin"], 2.0 / 0.5)
            np.testing.assert_array_equal(
                loaded["real_natoms_vec"].reshape(-1), [4, 4, 1, 1, 1]
            )

    def test_mixed_types_validate_indices_before_narrowing(self) -> None:
        (self.root / "type_map.raw").unlink()
        np.savetxt(self.root / "type.raw", np.zeros(4, dtype=np.int32), fmt="%d")
        np.save(
            self.set_dir / "real_atom_types.npy",
            np.array([[0, 1, 2**32, -1]], dtype=np.int64),
        )
        data = DeepmdData(str(self.root), type_map=["O", "H", "Si"])
        with self.assertRaisesRegex(ValueError, "Mixed atom types"):
            data.get_single_frame(0, num_worker=1)
        with self.assertRaisesRegex(ValueError, "Mixed atom types"):
            data.get_batch(1)

    def test_mixed_types_remap_integral_float_indices(self) -> None:
        np.savetxt(self.root / "type.raw", np.zeros(4, dtype=np.int32), fmt="%d")
        np.save(self.set_dir / "real_atom_types.npy", [[2.0, -1.0, 0.0, 1.0]])
        data = DeepmdData(str(self.root), type_map=["H", "O", "Si"])
        for loaded in (data.get_single_frame(0, num_worker=1), data.get_batch(1)):
            self.assertEqual(loaded["type"].dtype, np.int32)
            np.testing.assert_array_equal(loaded["type"].reshape(-1), [2, -1, 1, 0])
            np.testing.assert_array_equal(
                loaded["real_natoms_vec"].reshape(-1), [4, 4, 1, 1, 1]
            )

    def test_mixed_labels_follow_remapped_types_in_each_frame(self) -> None:
        np.savetxt(self.root / "type.raw", np.zeros(4, dtype=np.int32), fmt="%d")
        np.save(self.set_dir / "coord.npy", np.zeros((2, 12)))
        np.save(self.set_dir / "box.npy", np.tile(np.eye(3), (2, 1, 1)))
        np.save(self.set_dir / "real_atom_types.npy", [[0, 1, 0, -1], [1, 0, -1, 0]])
        compact = [[1, 2], [3, 4]]
        expanded = [[1, 0, 2, 0], [0, 3, 0, 4]]
        np.save(self.set_dir / "compact.npy", compact)
        np.save(self.set_dir / "expanded.npy", expanded)
        data = DeepmdData(str(self.root), type_map=["H", "O", "Si"], shuffle_test=False)
        data.add(
            "compact", 1, atomic=True, type_sel=[1], output_natoms_for_type_sel=True
        )
        data.add("expanded", 1, atomic=True, type_sel=[1])
        batch = data.get_test()
        np.testing.assert_array_equal(batch["compact"], expanded)
        np.testing.assert_array_equal(batch["expanded"], compact)
        np.testing.assert_array_equal(
            data.get_item_torch(1)["compact"][:, 0], expanded[1]
        )
        np.testing.assert_array_equal(data.avg("expanded"), [2.5])

    def test_mixed_types_reject_non_integer_values(self) -> None:
        np.savetxt(self.root / "type.raw", np.zeros(4, dtype=np.int32), fmt="%d")
        for value in (0.5, np.nan):
            with self.subTest(value=value):
                np.save(self.set_dir / "real_atom_types.npy", [[value, -1.0, 0.0, 1.0]])
                data = DeepmdData(str(self.root), type_map=["H", "O", "Si"])
                with self.assertRaisesRegex(ValueError, "Mixed atom types"):
                    data.get_single_frame(0, num_worker=1)
                with self.assertRaisesRegex(ValueError, "Mixed atom types"):
                    data.get_batch(1)

    def test_required_dataset_type_map_cannot_be_replaced(self) -> None:
        """A supplied model map does not make a required dataset map optional."""
        (self.root / "type_map.raw").unlink()
        with self.assertRaisesRegex(AssertionError, "must have type_map.raw"):
            DeepmdData(str(self.root), type_map=["O", "H"], optional_type_map=False)

    def test_model_map_preserves_virtual_spin_type_counts(self) -> None:
        """Unnamed virtual types remain part of the reader's numeric type domain."""
        fixture_dir = Path(__file__).parent.parent / "tf"
        model = json.loads((fixture_dir / "test_model_spin.json").read_text())["model"]
        system = fixture_dir / "model_spin"
        self.assertFalse((system / "type_map.raw").exists())
        stored_types = np.loadtxt(system / "type.raw", dtype=np.int32)
        counts = np.bincount(stored_types)
        self.assertGreater(len(counts), len(model["type_map"]))
        data = DeepmdDataSystem(
            [str(system)], batch_size=1, test_size=1, type_map=model["type_map"]
        )
        self.assertEqual(data.get_ntypes(), len(counts))
        np.testing.assert_array_equal(
            data.get_batch()["natoms_vec"],
            np.concatenate(([stored_types.size, stored_types.size], counts)),
        )

    def test_data_system_imports_without_preloading_dpmodel(self) -> None:
        """The generic reader imports independently of backend initialization."""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from deepmd.data.system import DeepmdDataSystem",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class _RaisingModifier:
    """A modifier whose ``modify_data`` always fails."""

    use_cache = True

    def modify_data(self, data: dict, data_sys: DeepmdData) -> None:
        raise ValueError("modifier failure")


class TestDeepmdDataModifierError(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        set_dir = self.root / "set.000"
        set_dir.mkdir()
        atom_types = np.array([0, 1], dtype=np.int32)
        np.savetxt(self.root / "type.raw", atom_types, fmt="%d")
        np.save(
            set_dir / "coord.npy",
            np.zeros((3, atom_types.size * 3), dtype=np.float32),
        )
        np.save(
            set_dir / "box.npy",
            np.tile(np.eye(3, dtype=np.float32).reshape(9), (3, 1)),
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_get_single_frame_propagates_modifier_error(self) -> None:
        data = DeepmdData(str(self.root), modifier=_RaisingModifier())
        # a failing modifier must surface its error, not be swallowed
        with self.assertRaises(ValueError):
            data.get_single_frame(0, num_worker=1)
        # and the unmodified frame must not be cached
        self.assertNotIn(0, data._modified_frame_cache)
