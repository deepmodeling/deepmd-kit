# SPDX-License-Identifier: LGPL-3.0-or-later
"""Preserve periodic-boundary semantics across batch normalization."""

import tempfile
import unittest
from pathlib import (
    Path,
)

import h5py
import numpy as np

from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.batch import (
    normalize_batch,
    split_batch,
)


def test_preserve_periodic_cells_and_absent_box_fields() -> None:
    cell = np.eye(3).reshape(1, 9)
    assert normalize_batch({"box": cell})["box"] is cell
    for mesh_size in (0, 1, 6, 7):
        batch = {"default_mesh": np.zeros(mesh_size, dtype=np.int32), "box": cell}
        normalized = normalize_batch(batch)
        assert "default_mesh" not in normalized
        assert normalized["box"] is (cell if mesh_size > 1 else None)
        assert batch["box"] is cell
    assert "box" not in normalize_batch({"default_mesh": np.zeros(0)})


class TestDeepmdDataSystemNopbc(unittest.TestCase):
    """A nopbc system may contain sets with and without stored cells."""

    def test_zero_box_placeholder_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            system = Path(tmpdir)
            (system / "type.raw").write_text("0 0\n")
            (system / "type_map.raw").write_text("H\n")
            (system / "nopbc").touch()
            container = system / "system.h5"
            coord = np.array([[0.0, 0.0, 0.0, 0.74, 0.0, 0.0]])
            arrays = {
                "set.000/coord.npy": coord,
                "set.001/coord.npy": coord,
                "set.001/box.npy": np.eye(3).reshape(1, 9),
            }
            with h5py.File(container, "w") as handle:
                handle["type.raw"] = [0, 0]
                handle["type_map.raw"] = [b"H"]
                handle["nopbc"] = []
                for name, array in arrays.items():
                    handle[name] = array
                    target = system / name
                    target.parent.mkdir(exist_ok=True)
                    np.save(target, array)

            for path in (system, container):
                data = DeepmdDataSystem(
                    [str(path)], "mixed:2", 2, type_map=["H"], shuffle_test=False
                )
                self.assertFalse(data.data_systems[0].pbc)
                for raw in (
                    next(data.iter_stat_batches(0)),
                    data.get_batch(),
                    data.get_test(0),
                ):
                    inputs, labels = split_batch(normalize_batch(raw))
                    self.assertEqual(raw["default_mesh"].size, 0)
                    self.assertTrue(np.allclose(raw["box"], 0.0))
                    self.assertFalse(labels["find_box"])
                    self.assertIsNone(inputs["box"])


if __name__ == "__main__":
    unittest.main()
