# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from pathlib import (
    Path,
)

import h5py
import numpy as np
import pytest

from deepmd.files.arrays import (
    DPH5Path,
    DPPath,
)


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


@pytest.mark.cpu_ci
class TestOSPath(PathTest, unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = DPPath(self.tempdir.name, "a")

    def tearDown(self) -> None:
        self.tempdir.cleanup()


@pytest.mark.cpu_ci
class TestH5Path(PathTest, H5PathTest):
    pass


@pytest.mark.cpu_ci
class TestH5PathReadOnly(H5PathTest):
    mode = "r"

    def test_write_operations_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "read-only"):
            (self.path / "value").save_numpy(np.ones(1))
        with self.assertRaisesRegex(ValueError, "read-only"):
            (self.path / "group").mkdir()


@pytest.mark.cpu_ci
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
