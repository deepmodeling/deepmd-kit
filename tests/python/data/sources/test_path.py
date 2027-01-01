# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from pathlib import (
    Path,
)

import h5py
import numpy as np
import pytest

from deepmd.data.paths import (
    is_lmdb,
    process_systems,
)
from deepmd.files.paths import (
    DPH5Path,
    DPPath,
)

pytestmark = pytest.mark.cpu_ci


class PathTest:
    path: DPPath

    def test_numpy(self) -> None:
        numpy_path = self.path / "testcase"
        initial = np.ones(3)
        self.assertFalse(numpy_path.is_file())
        numpy_path.save_numpy(initial)
        self.assertTrue(numpy_path.is_file())
        np.testing.assert_array_equal(numpy_path.load_numpy(), initial)

        replacement = np.arange(4)
        numpy_path.save_numpy(replacement)
        np.testing.assert_array_equal(numpy_path.load_numpy(), replacement)

    def test_dir(self) -> None:
        dir_path = self.path / "testcase"
        self.assertFalse(dir_path.is_dir())
        dir_path.mkdir()
        self.assertTrue(dir_path.is_dir())


class TestOSPath(PathTest, unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = DPPath(self.tempdir.name, "a")

    def tearDown(self) -> None:
        self.tempdir.cleanup()


class H5PathTest(unittest.TestCase):
    mode = "a"

    def setUp(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        filename = str(Path(tempdir.name) / "testcase.h5")
        with h5py.File(filename, "w"):
            pass
        self.path = DPPath(filename, self.mode)
        assert isinstance(self.path, DPH5Path)
        self.addCleanup(self.path.root.close)


class TestH5Path(PathTest, H5PathTest):
    pass


class TestH5PathReadOnly(H5PathTest):
    mode = "r"

    def test_write_operations_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "read-only"):
            (self.path / "value").save_numpy(np.ones(1))
        with self.assertRaisesRegex(ValueError, "read-only"):
            (self.path / "group").mkdir()


class TestSystemDiscovery(unittest.TestCase):
    def test_lmdb_paths_and_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            direct = root / "direct.lmdb"
            self.assertTrue(is_lmdb(str(direct)))
            self.assertFalse(is_lmdb(str(root)))
            direct.mkdir()
            parent = root / "collection"
            nested = parent / "nested" / "frames"
            nested.mkdir(parents=True)
            (nested / "data.mdb").touch()
            npy = parent / "npy"
            npy.mkdir()
            (npy / "type.raw").touch()

            found = process_systems([str(direct), str(parent)])

            self.assertEqual(found[0], str(direct))
            self.assertCountEqual(found, [str(direct), str(nested), str(npy)])

    def test_lmdb_pattern_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "train.lmdb"
            first.mkdir()
            second = root / "test.lmdb"
            second.mkdir()

            self.assertEqual(
                process_systems(str(root), patterns=["train*.lmdb"]),
                [str(first)],
            )

    def test_lmdb_is_terminal_even_when_patterns_exclude_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            internal = root / "frames.lmdb" / "nested"
            internal.mkdir(parents=True)
            (internal / "type.raw").touch()
            self.assertEqual(process_systems(str(root), patterns=["nested"]), [])

    def test_hdf5_datasets_require_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            container = Path(directory) / "systems.h5"
            with h5py.File(container, "w") as handle:
                handle.create_dataset("type.raw", data=[0])
                handle.create_dataset("nested/second.lmdb/type.raw", data=[0, 1])
            for path in (str(container), f"{container}#/nested/second.lmdb"):
                with self.assertRaisesRegex(ValueError, "NPY or LMDB"):
                    process_systems(path)


def test_hdf5_views_share_only_their_owner(tmp_path: Path) -> None:
    """Closing one cache scope must not invalidate another read of the file."""
    cache = tmp_path / "cache.h5"
    with h5py.File(cache, "w") as file:
        file.create_dataset("group/value", data=[7])
    first = DPPath(cache)
    second = DPPath(cache)
    assert isinstance(first, DPH5Path) and isinstance(second, DPH5Path)
    child = second / "group" / "value"
    try:
        assert child.root is second.root
        first.root.close()
        np.testing.assert_array_equal(child.load_numpy(), [7])
    finally:
        second.root.close()
