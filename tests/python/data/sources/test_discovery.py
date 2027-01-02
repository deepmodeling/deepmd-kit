# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from pathlib import (
    Path,
)

import h5py
import pytest

from deepmd.data.reading.paths import (
    is_lmdb,
    process_systems,
)


@pytest.mark.cpu_ci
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
