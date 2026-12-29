# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the frame-major grid/density branches in DeepmdData.

These keys are indexed by grid point rather than atom and must carry a
leading frame dimension matching the set's frame count, so that shuffling
never pairs a structure with another frame's grid or density label.
"""

import tempfile
import unittest
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.utils import random as dp_random

NATOMS = 3
NGRID = 5
NFRAMES = 4


class TestDeepmdDataGridDensity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.set_dir = self.root / "set.000"
        self.set_dir.mkdir()
        rng = np.random.default_rng(42)

        np.savetxt(self.root / "type.raw", np.zeros(NATOMS, dtype=np.int32), fmt="%d")
        np.save(
            self.set_dir / "coord.npy",
            rng.random((NFRAMES, NATOMS * 3), dtype=np.float32),
        )
        np.save(
            self.set_dir / "box.npy",
            np.eye(3, dtype=np.float32).reshape(1, 9).repeat(NFRAMES, axis=0),
        )
        np.save(
            self.set_dir / "type.npy",
            np.zeros((NFRAMES, NATOMS), dtype=np.int32),
        )
        self.set_data("grid", rng.random((NFRAMES, NGRID, 3), dtype=np.float32))
        self.set_data("density", rng.random((NFRAMES, NGRID, 1), dtype=np.float32))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def set_data(self, key: str, arr: np.ndarray | None) -> None:
        path = self.set_dir / f"{key}.npy"
        if arr is None:
            path.unlink(missing_ok=True)
        else:
            np.save(path, arr)

    def build_data(self, must: bool = True) -> DeepmdData:
        data = DeepmdData(str(self.root))
        data.add("coord", 3, atomic=True, must=True)
        data.add("box", 9, atomic=False, must=True)
        data.add("type", 1, atomic=True, must=True)
        data.add(
            "grid",
            3,
            atomic=False,
            must=must,
            high_prec=True,
            special_shape="frame_major",
        )
        data.add(
            "density",
            1,
            atomic=False,
            must=must,
            high_prec=True,
            special_shape="frame_major",
        )
        return data

    def test_load_set_frame_major(self) -> None:
        data = self.build_data()
        loaded = data._load_set(self.set_dir)
        self.assertEqual(loaded["find_grid"], 1.0)
        self.assertEqual(loaded["find_density"], 1.0)
        self.assertEqual(loaded["grid"].shape, (NFRAMES, NGRID, 3))
        self.assertEqual(loaded["density"].shape, (NFRAMES, NGRID, 1))

    def test_iter_test_uses_frame_major_extent_for_chunking(self) -> None:
        data = self.build_data()
        chunks = list(data.iter_test(chunk_atoms=NGRID * 2))
        self.assertEqual([chunk["box"].shape[0] for chunk in chunks], [2, 2])

    def test_single_frame(self) -> None:
        data = self.build_data()
        frame = data.get_single_frame(0, 0)
        self.assertEqual(frame["find_grid"], 1.0)
        self.assertEqual(frame["find_density"], 1.0)
        self.assertEqual(frame["grid"].shape, (NGRID, 3))
        self.assertEqual(frame["density"].shape, (NGRID, 1))

    def test_frame_count_mismatch(self) -> None:
        self.set_data("grid", np.zeros((NFRAMES - 1, NGRID, 3), dtype=np.float32))
        loaders = {
            "set": lambda data: data._load_set(self.set_dir),
            "single frame": lambda data: data.get_single_frame(0, 0),
        }
        for name, load in loaders.items():
            with self.subTest(loader=name):
                with self.assertRaisesRegex(ValueError, "frame count"):
                    load(self.build_data())

    def test_missing_frame_dimension(self) -> None:
        # stored without a leading frame dimension: rejected rather than
        # silently misaligned with the frames
        self.set_data("grid", np.zeros((NGRID, 3), dtype=np.float32))
        loaders = {
            "set": lambda data: data._load_set(self.set_dir),
            "single frame": lambda data: data.get_single_frame(0, 0),
        }
        for name, load in loaders.items():
            with self.subTest(loader=name):
                with self.assertRaisesRegex(ValueError, r"frame count|leading frame"):
                    load(self.build_data())

    def test_missing_file_optional(self) -> None:
        # optional labels absent: the loader must not fail and must signal
        # find=0 so that downstream code can skip the residual
        self.set_data("density", None)
        data = self.build_data(must=False)
        loaded = data._load_set(self.set_dir)
        self.assertEqual(loaded["find_density"], 0.0)
        frame = data.get_single_frame(0, 0)
        self.assertEqual(frame["find_density"], 0.0)

        labelled = self.root / "set.001"
        labelled.mkdir()
        for name in ("coord", "box", "type", "grid"):
            np.save(labelled / name, np.load(self.set_dir / f"{name}.npy"))
        np.save(labelled / "density.npy", np.ones((NFRAMES, NGRID, 1)))
        data = self.build_data(must=False)
        data.shuffle_test = False
        missing, present = data.iter_test(chunk_atoms=2 * NFRAMES * NGRID)
        self.assertEqual(missing["find_density"], 0.0)
        self.assertEqual(missing["density"].shape, (NFRAMES, 0, 1))
        self.assertEqual(present["find_density"], 1.0)
        self.assertEqual(present["density"].shape, (NFRAMES, NGRID, 1))

    def test_invalid_frame_major_layout(self) -> None:
        invalid = (
            ("wrong trailing width", (NFRAMES, NGRID, 4), "ndof"),
            ("divisible wrong width", (NFRAMES, NGRID, 6), "ndof"),
            ("invalid flattened width", (NFRAMES, NGRID * 3 + 1), "ndof"),
            ("empty", (NFRAMES, 0, 3), "at least one point"),
            ("rank four", (NFRAMES, 1, NGRID, 3), "must have shape"),
        )
        loaders = {
            "set": lambda data: data._load_set(self.set_dir),
            "single frame": lambda data: data.get_single_frame(0, 0),
        }
        for case, shape, message in invalid:
            self.set_data("grid", np.zeros(shape, dtype=np.float32))
            for loader_name, load in loaders.items():
                with self.subTest(case=case, loader=loader_name):
                    with self.assertRaisesRegex(ValueError, message):
                        load(self.build_data())

        # A correctly flattened frame-major array remains accepted.
        self.set_data("grid", np.zeros((NFRAMES, NGRID * 3), dtype=np.float32))
        loaded = self.build_data()._load_set(self.set_dir)
        self.assertEqual(loaded["find_grid"], 1.0)

    def test_ragged_mixed_batch_clear_error(self) -> None:
        # mixed batching across systems with different ngrid must fail with
        # a clear message instead of a raw numpy shape error
        from deepmd.data.system import (
            DeepmdDataSystem,
        )

        other = self.root / "other"
        folder = other / "set.000"
        folder.mkdir(parents=True)
        np.savetxt(other / "type.raw", np.zeros(NATOMS), fmt="%d")
        for key in ("coord.npy", "box.npy"):
            np.save(folder / key, np.load(self.set_dir / key))
        np.save(folder / "density.npy", np.zeros((NFRAMES, NGRID + 1, 1)))
        data = DeepmdDataSystem([str(self.root), str(other)], "mixed:2", 1)
        data.add("density", 1, special_shape="frame_major")
        with (
            patch.object(dp_random, "choice", side_effect=[0, 1]),
            self.assertRaisesRegex(ValueError, "extent"),
        ):
            data.get_batch()

    def test_grid_density_extent_mismatch(self) -> None:
        # grid and density must carry the same number of points per frame
        self.set_data("density", np.zeros((NFRAMES, NGRID + 2, 1), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "extents"):
            self.build_data()._load_set(self.set_dir)

    def test_extent_mismatch_single_frame(self) -> None:
        # the PT training path (get_item_torch -> get_single_frame) assembles
        # each frame key by key; the extent cross-check must run there too,
        # or a 1-point density broadcasts silently against the ngrid-point
        # prediction in the loss
        self.set_data("density", np.zeros((NFRAMES, 1, 1), dtype=np.float32))
        data = self.build_data()
        with self.assertRaisesRegex(ValueError, "extents"):
            data.get_item_torch(0)

    def test_equivalent_grid_layouts_across_sets(self) -> None:
        other = self.root / "set.001"
        other.mkdir()
        for key in ("coord", "box", "type", "density"):
            np.save(other / key, np.load(self.set_dir / f"{key}.npy"))
        grid = np.arange(2 * NFRAMES * NGRID * 3).reshape(2, NFRAMES, NGRID, 3)
        for flat in (0, 1):
            for index, directory in enumerate((self.set_dir, other)):
                points = grid[index]
                if index == flat:
                    points = points.reshape(NFRAMES, -1)
                np.save(directory / "grid.npy", points)
            data = self.build_data()
            data.shuffle_test = False
            for index in (0, 1):
                frame = data.get_item_torch(index * NFRAMES)
                np.testing.assert_array_equal(frame["grid"], grid[index, 0])
            for size in (NFRAMES, 2 * NFRAMES):
                with self.subTest(flat=flat, size=size):
                    chunks = list(data.iter_test(chunk_atoms=size * NGRID))
                    self.assertEqual(len(chunks), 2 * NFRAMES // size)
                    actual = np.concatenate([c["grid"] for c in chunks])
                    np.testing.assert_array_equal(actual, grid.reshape(-1, NGRID, 3))

    def test_cross_set_extent_mismatch(self) -> None:
        # two sets of one system must agree on the frame-major extent;
        # numpy would otherwise fail with a raw shape error in get_test
        set1 = self.root / "set.001"
        set1.mkdir()
        rng = np.random.default_rng(1)
        np.save(set1 / "coord.npy", rng.random((NFRAMES, NATOMS * 3), dtype=np.float32))
        np.save(
            set1 / "box.npy",
            np.eye(3, dtype=np.float32).reshape(1, 9).repeat(NFRAMES, axis=0),
        )
        np.save(set1 / "type.npy", np.zeros((NFRAMES, NATOMS), dtype=np.int32))
        np.save(
            set1 / "grid.npy", rng.random((NFRAMES, NGRID + 3, 3), dtype=np.float32)
        )
        np.save(
            set1 / "density.npy", rng.random((NFRAMES, NGRID + 3, 1), dtype=np.float32)
        )
        with self.assertRaisesRegex(ValueError, "extents"):
            self.build_data().get_test()

    def test_property_named_density_not_hijacked(self) -> None:
        # a user property named "density" without a special_shape declaration
        # must load through the ordinary path, not the frame-major branch
        self.set_data("density", np.zeros((NFRAMES, 2), dtype=np.float32))
        data = DeepmdData(str(self.root))
        data.add("coord", 3, atomic=True, must=True)
        data.add("box", 9, atomic=False, must=True)
        data.add("type", 1, atomic=True, must=True)
        data.add("density", 2, atomic=False, must=True)
        loaded = data._load_set(self.set_dir)
        self.assertEqual(loaded["find_density"], 1.0)
        self.assertEqual(loaded["density"].shape, (NFRAMES, 2))


if __name__ == "__main__":
    unittest.main()
