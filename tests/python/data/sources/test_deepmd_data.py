# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import (
    chdir,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    sampling_rng,
)
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.files.paths import (
    DPPath,
)

from ....cases.data.columns import (
    write_system,
)

pytestmark = pytest.mark.usefixtures("preserve_data_rng")


@pytest.mark.parametrize("name", ["data.h5", "data"])
def test_relative_readers_hold_distinct_files(tmp_path: Path, name: str) -> None:
    readers = []
    for index in (1, 2):
        root = tmp_path / str(index)
        write_system(
            root / name,
            np.array([0]),
            [{"coord": np.full((1, 3), index), "box": np.eye(3)}],
        )
        with chdir(root):
            readers.append(DeepmdData(name))
    assert [reader.get_test()["coord"][0, 0] for reader in readers] == [1, 2]
    assert readers[0].system_path.path == str(tmp_path / "1" / name)
    separator = "#/" if name.endswith(".h5") else "/"
    assert readers[0].state_dict()["identity"]["sets"] == [f"{name}{separator}set.000"]


@pytest.mark.parametrize("name", ["data.h5", "data"])
def test_only_directories_and_groups_are_sets(tmp_path: Path, name: str) -> None:
    path = write_system(
        tmp_path / name,
        np.array([0]),
        [{"coord": np.ones((1, 3)), "box": np.eye(3)}],
    )
    root = DPPath(path, mode="a")
    (root / "set.000.zip").save_numpy(np.zeros(1))
    (root / "archive.000").save_numpy(np.zeros(1))
    (root / "incomplete.000").mkdir()
    np.testing.assert_array_equal(DeepmdData(path).get_batch(1)["coord"], 1)
    with pytest.raises(FileNotFoundError, match=r"directories or groups.*archive"):
        DeepmdData(path, set_prefix="archive")
    with pytest.raises((FileNotFoundError, KeyError), match=r"coord\.npy"):
        DeepmdData(path, set_prefix="incomplete")


@pytest.mark.parametrize("batch_size", [True, [True]])
def test_batch_size_excludes_booleans(
    tmp_path: Path, batch_size: int | list[int]
) -> None:
    path = write_system(
        tmp_path, np.array([0]), [{"coord": np.ones((1, 3)), "box": np.eye(3)}]
    )
    with pytest.raises(ValueError, match="positive integer"):
        DeepmdDataSystem([path], batch_size)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows locks mapped files")
def test_new_reader_detects_replacement_with_same_timestamp(tmp_path: Path) -> None:
    path = write_system(
        tmp_path,
        np.array([0]),
        [{"coord": np.zeros((1, 3)), "box": np.eye(3)}],
    )
    first = DeepmdData(path)
    np.testing.assert_array_equal(first.get_test()["coord"], 0)
    source = tmp_path / "set.000" / "coord.npy"
    replacement = tmp_path / "replacement.npy"
    np.save(replacement, np.full((1, 3), 12.0))
    stamp = source.stat().st_mtime_ns
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(source)
    np.testing.assert_array_equal(DeepmdData(path).get_test()["coord"], 12)


def test_cached_numpy_set_applies_copy_weights_once(tmp_path: Path) -> None:
    sets = [
        {
            "coord": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            "box": np.tile(np.eye(3).reshape(1, 9), (2, 1)),
            "numb_copy": np.array([2, 1]),
        },
        {
            "coord": np.array([[2.0, 0.0, 0.0]]),
            "box": np.eye(3).reshape(1, 9),
            "numb_copy": np.array([0]),
        },
    ]
    write_system(tmp_path, np.array([0]), sets)
    data = DeepmdData(str(tmp_path))

    assert data.get_mean_batch_nframes(8) == 3
    for _ in range(3):
        batch = data.get_batch(8)
        np.testing.assert_array_equal(np.sort(batch["coord"][:, 0]), [0, 0, 1])


@pytest.mark.parametrize("hdf5", [False, True])
@pytest.mark.parametrize("shuffle", [False, True])
def test_labels_follow_source_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hdf5: bool, shuffle: bool
) -> None:
    """Copy weights, shuffling and truncation apply equally to every label."""
    sets = []
    matrices = np.arange(4 * 36).reshape(4, 6, 6)
    forces = np.arange(6 * 6).reshape(6, 6)
    for index in range(3):
        frames = np.arange(2 * index, 2 * index + 2)
        columns = {
            "coord": np.repeat(frames[:, None], 6, axis=1),
            "box": np.tile(np.eye(3).reshape(1, 9), (2, 1)),
            "atomic_volume": frames,
            "atom_atomic_volume": np.stack((frames, -frames), axis=1),
        }
        if index != 1:
            columns["force"] = forces[frames]
            columns["atomic_pref"] = np.stack((frames, frames + 1), axis=1)
            columns["fparam"] = np.full((2, 2), index)
        if index != 2:
            columns["hessian"] = matrices[frames]
        sets.append(columns)
    sets[0]["numb_copy"] = np.array([1, 2])
    path = write_system(
        tmp_path / "system.h5" if hdf5 else tmp_path, np.array([1, 0]), sets
    )

    monkeypatch.setattr(sampling_rng, "shuffle", np.random.RandomState(1).shuffle)
    data = DeepmdData(str(path), shuffle_test=shuffle)
    data.add_data_requirements(
        [
            DataRequirementItem("atomic_volume", 1, must=True),
            DataRequirementItem("atom_atomic_volume", 1, atomic=True, must=True),
            DataRequirementItem("force", 3, atomic=True),
            DataRequirementItem("atom_pref", 1, atomic=True, repeat=3, default=1),
            DataRequirementItem("fparam", 2, default=[3, 4], source_policy="default"),
            DataRequirementItem("hessian", 1),
        ]
    )
    order = (
        np.random.RandomState(1).permutation([0, 1, 1, 2, 3, 4, 5])[:6]
        if shuffle
        else np.arange(6)
    )
    axes = [3, 4, 5, 0, 1, 2]
    labelled = order // 2 != 1
    expected = np.stack((order + 1, order), axis=1)
    expected[~labelled] = 1
    expected_force = forces[order][:, axes]
    expected_force[~labelled] = 0
    dense = data.get_test(ntests=len(order))
    np.testing.assert_array_equal(dense["atomic_volume"][:, 0], order)
    np.testing.assert_array_equal(
        dense["atom_atomic_volume"], np.stack((-order, order), axis=1)
    )
    np.testing.assert_array_equal(dense["find_force"], labelled)
    np.testing.assert_array_equal(dense["force"], expected_force)
    np.testing.assert_array_equal(dense["find_atom_pref"], labelled)
    np.testing.assert_array_equal(dense["atom_pref"], np.repeat(expected, 3, axis=1))
    assert dense["find_fparam"] == 1.0
    np.testing.assert_array_equal(dense["fparam"][~labelled], [[3, 4], [3, 4]])
    for source, values in ((0, [1, 0]), (2, [1, 1])):
        frame = data.get_single_frame(source)
        np.testing.assert_array_equal(
            frame["atom_pref"], np.repeat(values, 3).reshape(2, 3)
        )
    for budget in (36, 1_000_000):
        chunks = list(data.iter_test(chunk_atoms=budget, numb_test=6))
        np.testing.assert_array_equal(
            np.concatenate([chunk["coord"][:, 0] for chunk in chunks]), order
        )
        np.testing.assert_array_equal(
            np.concatenate([chunk["force"] for chunk in chunks]), expected_force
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


@pytest.mark.parametrize("name", ["system", "system.h5"])
def test_duplicate_source_elements_cannot_collapse_type_indices(
    tmp_path: Path, name: str
) -> None:
    path = write_system(
        tmp_path / name,
        np.array([0, 1]),
        [{"coord": np.zeros((1, 6)), "box": np.eye(3).reshape(1, 9)}],
        type_map=["O", "O"],
    )
    with pytest.raises(ValueError, match=r"type_map\.raw.*unique"):
        DeepmdData(path, type_map=["O", "H"])


def test_hessian_frame_count_before_slicing(tmp_path: Path) -> None:
    """A selected prefix still belongs to a complete set of paired labels."""
    (tmp_path / "type.raw").write_text("0\n1\n")
    (tmp_path / "nopbc").touch()
    folder = tmp_path / "set.000"
    folder.mkdir()
    np.save(folder / "coord.npy", np.zeros((2, 6)))
    np.save(folder / "hessian.npy", np.zeros((3, 6, 6)))
    data = DeepmdData(str(tmp_path), shuffle_test=False)
    data.add_data_requirements([DataRequirementItem("hessian", 1)])
    with pytest.raises(ValueError, match="expected 2 frames"):
        next(data.iter_test(chunk_atoms=36, numb_test=1))


@pytest.mark.parametrize("hdf5", [False, True])
def test_uniform_numpy_counts_undersized_sets(tmp_path: Path, hdf5: bool) -> None:
    paths = []
    container = tmp_path / "systems.h5"
    for index, sizes in enumerate(((1, 5), (2, 8))):
        sets = [
            {
                "coord": np.full((size, 3), index, dtype=np.float64),
                "box": np.tile(np.eye(3).reshape(1, 9), (size, 1)),
            }
            for size in sizes
        ]
        paths.append(
            write_system(
                container if hdf5 else tmp_path,
                np.array([0]),
                sets,
                group=f"system_{index}",
            )
        )
    data = DeepmdDataSystem(paths, [3, 5], auto_prob_style="prob_uniform")
    means = [
        np.mean([data.get_batch(sys_idx=index)["coord"].shape[0] for _ in range(4)])
        for index in range(2)
    ]
    np.testing.assert_allclose(means, [2, 3.5])
    np.testing.assert_allclose(data.sys_probs * means, [14 / 11, 14 / 11])
    data = DeepmdDataSystem(paths, "mixed:4", auto_prob_style="prob_uniform")
    np.testing.assert_allclose(data.sys_probs, [0.5, 0.5])
    assert data.uniform_sampling_mass == 0.5
    assert data.get_batch()["coord"].shape[0] == 4


class TestDeepmdDataTypeMap(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.set_dir = self.root / "set.000"

        coord = np.zeros((4, 3))
        coord[:, 0] = [0.0, 0.4, 2.0, 4.0]
        write_system(
            self.root,
            np.array([0, 1, 0, 1], dtype=np.int32),
            [{"coord": coord.reshape(1, -1), "box": 6.0 * np.eye(3).reshape(1, 9)}],
            type_map=["O", "H", "Si"],
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_remap_with_unused_types(self) -> None:
        np.save(self.set_dir / "coord.npy", np.repeat(np.arange(4), 3)[None])
        data = DeepmdData(str(self.root), type_map=["H", "O", "Si"])

        expected_atom_types = np.array([1, 0, 1, 0], dtype=np.int32)
        np.testing.assert_array_equal(data.atom_type, expected_atom_types)
        self.assertEqual(data.type_map, ["H", "O", "Si"])

        loaded = data.get_batch(1)
        np.testing.assert_array_equal(loaded["type"], [[0, 0, 1, 1]])
        np.testing.assert_array_equal(
            loaded["coord"].reshape(-1, 3)[:, 0], [1, 3, 0, 2]
        )

    def test_pair_margin_without_dataset_type_map(self) -> None:
        """A model map sizes the margin table without naming the dataset types."""
        (self.root / "type_map.raw").unlink()
        data = DeepmdData(str(self.root), type_map=["O", "H", "Si"])
        data.add_data_requirements([DataRequirementItem("pair_margin", 1, default=0.5)])
        for loaded in (data.get_single_frame(0), data.get_batch(1)):
            self.assertEqual(float(loaded["find_pair_margin"]), 1.0)
            np.testing.assert_allclose(loaded["pair_margin"], 0.4 / 0.5)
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
        np.save(self.set_dir / "real_atom_types.npy", [[0, -1, 2, 1]])
        np.save(self.set_dir / "real_atom_numbs.npy", [[1, 1, 1]])
        data = DeepmdData(str(self.root), type_map=["O", "H", "Si"])
        data.add_data_requirements([DataRequirementItem("pair_margin", 1, default=0.5)])
        self.assertEqual(data.get_ntypes(), 3)
        for loaded in (data.get_single_frame(0), data.get_batch(1)):
            np.testing.assert_allclose(loaded["pair_margin"], 2.0 / 0.5)
            np.testing.assert_array_equal(
                loaded["real_natoms_vec"].reshape(-1), [4, 4, 1, 1, 1]
            )

    def test_fixed_types_validate_indices_before_remapping(self) -> None:
        for value in (-2, 1.5, 2**32):
            (self.root / "type.raw").write_text(f"0 1 {value} 1\n")
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "type.raw"),
            ):
                DeepmdData(str(self.root), type_map=["H", "O", "Si"])

    def test_mixed_types_validate_indices_before_narrowing(self) -> None:
        np.savetxt(self.root / "type.raw", np.zeros(4, dtype=np.int32), fmt="%d")
        for value, named in ((0.5, True), (np.nan, True), (2**32, False)):
            with self.subTest(value=value, named=named):
                if not named:
                    (self.root / "type_map.raw").unlink()
                np.save(self.set_dir / "real_atom_types.npy", [[0, 1, value, -1]])
                data = DeepmdData(str(self.root), type_map=["H", "O", "Si"])
                with self.assertRaisesRegex(ValueError, "Mixed atom types"):
                    data.get_single_frame(0)
                with self.assertRaisesRegex(ValueError, "Mixed atom types"):
                    data.get_batch(1)

    def test_mixed_types_remap_integral_float_indices(self) -> None:
        np.savetxt(self.root / "type.raw", np.zeros(4, dtype=np.int32), fmt="%d")
        np.save(self.set_dir / "real_atom_types.npy", [[2.0, -1.0, 0.0, 1.0]])
        data = DeepmdData(str(self.root), type_map=["H", "O", "Si"])
        for loaded in (data.get_single_frame(0), data.get_batch(1)):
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
        data.add_data_requirements(
            [
                DataRequirementItem(
                    "compact",
                    1,
                    atomic=True,
                    type_sel=[1],
                    output_natoms_for_type_sel=True,
                ),
                DataRequirementItem("expanded", 1, atomic=True, type_sel=[1]),
            ]
        )
        batch = data.get_test()
        np.testing.assert_array_equal(batch["compact"], expanded)
        np.testing.assert_array_equal(batch["expanded"], compact)
        np.testing.assert_array_equal(
            data.get_single_frame(1)["compact"][:, 0], expanded[1]
        )

    def test_required_dataset_type_map_cannot_be_replaced(self) -> None:
        """A supplied model map does not make a required dataset map optional."""
        (self.root / "type_map.raw").unlink()
        with self.assertRaisesRegex(AssertionError, "must have type_map.raw"):
            DeepmdData(str(self.root), type_map=["O", "H"], optional_type_map=False)

    def test_model_map_preserves_unnamed_type_counts(self) -> None:
        """A model type map cannot truncate the numeric types stored on disk."""
        (self.root / "type_map.raw").unlink()
        np.savetxt(self.root / "type.raw", [0, 2, 1, 2], fmt="%d")
        data = DeepmdDataSystem([str(self.root)], batch_size=1, type_map=["Ni", "O"])
        self.assertEqual(data.get_ntypes(), 3)
        np.testing.assert_array_equal(data.get_batch()["natoms_vec"], [4, 4, 1, 1, 2])


def test_data_system_imports_without_torch() -> None:
    """Import the generic array reader in a clean process without loading Torch."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from deepmd.data.array.system import DeepmdDataSystem; "
            "assert 'torch' not in sys.modules",
        ],
        check=True,
    )
