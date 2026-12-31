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
import pytest

from deepmd.data import random as dp_random
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
)

from ...support.sampling import preserve_data_rng as preserve_data_rng

pytestmark = pytest.mark.usefixtures("preserve_data_rng")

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
        data.add_data_requirements(
            [
                DataRequirementItem(
                    key, width, must=must, high_prec=True, special_shape="frame_major"
                )
                for key, width in (("grid", 3), ("density", 1))
            ]
        )
        return data

    def test_missing_file_optional(self) -> None:
        """Mark an absent optional density as unavailable in every read mode."""
        self.set_data("density", None)
        data = self.build_data(must=False)
        loaded = data.get_test()
        self.assertEqual(loaded["find_density"], 0.0)
        frame = data.get_single_frame(0)
        self.assertEqual(frame["find_density"], 0.0)

        labelled = self.root / "set.001"
        labelled.mkdir()
        for name in ("coord", "box", "grid"):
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
            ("wrong frame count", (NFRAMES - 1, NGRID, 3), "frame count"),
            ("missing frame axis", (NGRID, 3), "frame count|leading frame"),
            ("wrong trailing width", (NFRAMES, NGRID, 4), "ndof"),
            ("divisible wrong width", (NFRAMES, NGRID, 6), "ndof"),
            ("invalid flattened width", (NFRAMES, NGRID * 3 + 1), "ndof"),
            ("empty", (NFRAMES, 0, 3), "at least one point"),
            ("rank four", (NFRAMES, 1, NGRID, 3), "must have shape"),
        )
        loaders = {
            "batch": lambda data: data.get_batch(1),
            "validation": lambda data: data.get_test(),
            "single frame": lambda data: data.get_single_frame(0),
        }
        for case, shape, message in invalid:
            self.set_data("grid", np.zeros(shape, dtype=np.float32))
            for loader_name, load in loaders.items():
                with self.subTest(case=case, loader=loader_name):
                    with self.assertRaisesRegex(ValueError, message):
                        load(self.build_data())

    def test_ragged_mixed_batch_clear_error(self) -> None:
        """A batch requires a shared grid extent across its systems."""
        other = self.root / "other"
        folder = other / "set.000"
        folder.mkdir(parents=True)
        np.savetxt(other / "type.raw", np.zeros(NATOMS), fmt="%d")
        for key in ("coord.npy", "box.npy"):
            np.save(folder / key, np.load(self.set_dir / key))
        np.save(folder / "density.npy", np.zeros((NFRAMES, NGRID + 1, 1)))
        data = DeepmdDataSystem([str(self.root), str(other)], "mixed:2")
        data.add_data_requirements(
            [DataRequirementItem("density", 1, special_shape="frame_major")]
        )
        with (
            patch.object(dp_random, "choice", side_effect=[0, 1]),
            self.assertRaisesRegex(ValueError, "extent"),
        ):
            data.get_batch()

    def test_grid_density_extent_mismatch(self) -> None:
        # grid and density must carry the same number of points per frame
        self.set_data("density", np.zeros((NFRAMES, NGRID + 2, 1), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "extents"):
            self.build_data().get_test()

    def test_extent_mismatch_single_frame(self) -> None:
        # A single density value would silently broadcast across the entire grid.
        self.set_data("density", np.zeros((NFRAMES, 1, 1), dtype=np.float32))
        data = self.build_data()
        with self.assertRaisesRegex(ValueError, "extents"):
            data.get_single_frame(0)

    def test_equivalent_grid_layouts_across_sets(self) -> None:
        other = self.root / "set.001"
        other.mkdir()
        ids = np.arange(2 * NFRAMES)
        grid = np.arange(len(ids) * NGRID * 3).reshape(len(ids), NGRID, 3)
        density = np.arange(len(ids) * NGRID).reshape(len(ids), NGRID, 1)
        order = ids.reshape(2, NFRAMES).T.ravel()

        def interleave(rows: np.ndarray) -> None:
            rows[:] = order

        for flat in (0, 1):
            for index, directory in enumerate((self.set_dir, other)):
                rows = ids[index * NFRAMES : (index + 1) * NFRAMES]
                points = grid[rows]
                if index == flat:
                    points = points.reshape(NFRAMES, -1)
                coord = np.repeat(rows[:, None], 3 * NATOMS, axis=1)
                np.save(directory / "coord.npy", coord)
                np.save(directory / "box.npy", np.tile(np.eye(3).ravel(), (NFRAMES, 1)))
                np.save(directory / "grid.npy", points)
                np.save(directory / "density.npy", density[rows])
            with patch.object(dp_random, "shuffle", interleave):
                data = self.build_data()
                dense = data.get_test()
                for key in ("grid", "density"):
                    self.assertEqual(dense[f"find_{key}"], 1.0)
                np.testing.assert_array_equal(dense["coord"][:, 0], order)
                np.testing.assert_array_equal(dense["grid"], grid[order])
                np.testing.assert_array_equal(dense["density"], density[order])
                for size in (2, NFRAMES, 2 * NFRAMES):
                    chunks = list(data.iter_test(chunk_atoms=size * NGRID))
                    self.assertEqual(
                        [len(c["coord"]) for c in chunks], [size] * (len(ids) // size)
                    )
                    for key in ("coord", "grid", "density"):
                        np.testing.assert_array_equal(
                            np.concatenate([c[key] for c in chunks]), dense[key]
                        )
            for row in (1, NFRAMES):
                frame = data.get_single_frame(row)
                self.assertEqual(frame["find_grid"], 1.0)
                self.assertEqual(frame["find_density"], 1.0)
                self.assertEqual(frame["coord"].flat[0], row)
                np.testing.assert_array_equal(frame["grid"], grid[row])
                np.testing.assert_array_equal(frame["density"], density[row])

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
        data.add_data_requirements([DataRequirementItem("density", 2, must=True)])
        loaded = data.get_test()
        self.assertEqual(loaded["find_density"], 1.0)
        self.assertEqual(loaded["density"].shape, (NFRAMES, 2))


if __name__ == "__main__":
    unittest.main()
