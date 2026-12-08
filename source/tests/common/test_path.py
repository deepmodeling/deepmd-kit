# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest
import weakref
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import h5py
import numpy as np

from deepmd.utils.data_system import (
    process_systems,
)
from deepmd.utils.path import (
    DPH5Path,
    DPPath,
)


class PathTest:
    path: DPPath

    def test_numpy(self) -> None:
        numpy_path = self.path / "testcase"
        arr1 = np.ones(3)
        self.assertFalse(numpy_path.is_file())
        numpy_path.save_numpy(arr1)
        self.assertTrue(numpy_path.is_file())
        arr2 = numpy_path.load_numpy()
        np.testing.assert_array_equal(arr1, arr2)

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


class TestH5Path(PathTest, unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        h5file = str((Path(self.tempdir.name) / "testcase.h5").resolve())
        with h5py.File(h5file, "w") as f:
            pass
        self.path = DPPath(h5file, "a")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_reader_sees_written_dataset_after_writer_is_collected(self) -> None:
        """Lookup and glob reflect flushed names, even with separate handles."""
        assert isinstance(self.path, DPH5Path)
        self.path.root.create_dataset("existing", data=[0])
        reader = DPH5Path(self.path.root_path)
        with reader.root:
            writer_handle = weakref.ref(self.path.root)
            self.assertIsNot(self.path.root, reader.root)
            self.assertTrue((reader / "existing").is_file())

            (self.path / "new_data").save_numpy(np.ones(1))
            entry = reader / "new_data"
            self.assertTrue(entry.is_file())
            del self.path
            self.assertIsNone(writer_handle())

            self.assertTrue(entry.is_file())
            self.assertEqual(
                [match.name for match in reader.glob("new_*")], ["new_data"]
            )

    def test_write_and_exclusive_modes_create_and_truncate(self) -> None:
        """Create/truncate/append modes must work on new files and never bypass 'w'/'x'."""
        fresh_w = str(Path(self.tempdir.name) / "fresh_write.h5")
        first = DPH5Path(fresh_w, "w")
        try:
            (first / "stale").save_numpy(np.array([1.0]))
            self.assertTrue((first / "stale").is_file())
            with self.assertRaisesRegex(OSError, "exists"):
                DPH5Path(fresh_w, "x")
        finally:
            first.root.close()

        # Re-opening with mode="w" must truncate rather than reusing stale state.
        reopened = DPH5Path(fresh_w, "w")
        try:
            self.assertFalse((reopened / "stale").is_file())
        finally:
            reopened.root.close()

        # Append mode on a brand-new file must create it without FileNotFoundError.
        fresh_a = str(Path(self.tempdir.name) / "fresh_append.h5")
        appended = DPH5Path(fresh_a, "a")
        try:
            (appended / "val").save_numpy(np.array([2.0]))
            self.assertTrue((appended / "val").is_file())
        finally:
            appended.root.close()


class TestH5PathReadOnly(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        h5file = str((Path(self.tempdir.name) / "testcase.h5").resolve())
        with h5py.File(h5file, "w"):
            pass
        self.path = DPPath(h5file, "r")

    def tearDown(self) -> None:
        assert isinstance(self.path, DPH5Path)
        self.path.root.close()
        self.tempdir.cleanup()

    def test_write_operations_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "read-only"):
            (self.path / "value").save_numpy(np.ones(1))
        with self.assertRaisesRegex(ValueError, "read-only"):
            (self.path / "group").mkdir()

    def test_readonly_reopen_sees_same_size_rewrite_with_frozen_stat(self) -> None:
        """Coarse timestamps or reused inodes cannot serve stale HDF5 reads."""
        sample = Path(self.tempdir.name) / "sample.h5"
        replacement = Path(self.tempdir.name) / "replacement.h5"
        inplace_src = Path(self.tempdir.name) / "inplace.h5"
        with h5py.File(sample, "w") as fp:
            fp.create_dataset("energy", data=np.array([[1.0]]))
        with h5py.File(replacement, "w") as fp:
            fp.create_dataset("energy", data=np.array([[42.0]]))
        with h5py.File(inplace_src, "w") as fp:
            fp.create_dataset("energy", data=np.array([[99.0]]))

        frozen_stat = os.stat(sample)
        self.assertEqual(replacement.stat().st_size, frozen_stat.st_size)
        self.assertEqual(inplace_src.stat().st_size, frozen_stat.st_size)

        with patch("deepmd.utils.path.os.stat", return_value=frozen_stat):
            first = DPH5Path(str(sample), "r")
            self.addCleanup(first.root.close)
            np.testing.assert_array_equal((first / "energy").load_numpy(), [[1.0]])

            # Atomic replacement with identical stat metadata must give new
            # readers the new snapshot while keeping old readers pinned.
            os.replace(replacement, sample)
            second = DPH5Path(str(sample), "r")
            self.addCleanup(second.root.close)
            np.testing.assert_array_equal((second / "energy").load_numpy(), [[42.0]])
            np.testing.assert_array_equal((first / "energy").load_numpy(), [[1.0]])

            # Same-size in-place rewrite preserving mtime must also be visible.
            new_bytes = inplace_src.read_bytes()
            with sample.open("r+b") as fp:
                fp.write(new_bytes)
            os.utime(sample, ns=(frozen_stat.st_atime_ns, frozen_stat.st_mtime_ns))
            third = DPH5Path(str(sample), "r")
            self.addCleanup(third.root.close)
            np.testing.assert_array_equal((third / "energy").load_numpy(), [[99.0]])


class TestSystemDiscovery(unittest.TestCase):
    def test_lmdb_paths_and_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            direct = root / "direct.lmdb"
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

    def test_hdf5_paths_expand_inside_containers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            container = Path(directory) / "systems.h5"
            with h5py.File(container, "w") as handle:
                handle.create_dataset("first/type.raw", data=[0])
                handle.create_dataset("nested/second/type.raw", data=[0, 1])
            expected = [f"{container}#/first", f"{container}#/nested/second"]
            self.assertEqual(process_systems(str(container)), expected)
            self.assertEqual(
                process_systems([expected[1], expected[0]]), expected[::-1]
            )
            self.assertEqual(
                process_systems("systems.h5#/nested", root_dir=directory),
                [expected[1]],
            )
