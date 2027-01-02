# SPDX-License-Identifier: LGPL-3.0-or-later
"""Preserve periodic-boundary semantics across batch normalization."""

import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.train.sampling.delivery.batch import (
    normalize_batch,
    split_batch,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdDataSystem,
)
from tests.cases.sources.npy import (
    write_system,
)

pytestmark = [pytest.mark.cpu_ci, pytest.mark.usefixtures("preserve_data_rng")]


def test_preserve_periodic_cells_and_absent_box_fields() -> None:
    cell = np.eye(3).reshape(1, 9)
    assert normalize_batch({"box": cell})["box"] is cell
    assert normalize_batch({"box": None})["box"] is None
    assert "box" not in normalize_batch({})


class TestDeepmdDataSystemNopbc(unittest.TestCase):
    """A nopbc system may contain sets with and without stored cells."""

    def test_zero_box_placeholder_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            system = Path(tmpdir)
            coord = np.array([[0.0, 0.0, 0.0, 0.74, 0.0, 0.0]])
            sets = [{"coord": coord}, {"coord": coord, "box": np.eye(3).reshape(1, 9)}]
            write_system(system, np.array([0, 0]), sets, type_map=["H"])
            (system / "nopbc").touch()
            data = DeepmdDataSystem(
                [str(system)], "mixed:2", type_map=["H"], shuffle_test=False
            )
            self.assertFalse(data.data_systems[0].pbc)
            for raw in (
                next(data.iter_stat_batches(0)),
                data.get_batch(),
            ):
                inputs, labels = split_batch(normalize_batch(raw))
                self.assertIsNone(raw["box"])
                self.assertFalse(labels["find_box"])
                self.assertIsNone(inputs["box"])
            test = data.data_systems[0].get_test()
            np.testing.assert_array_equal(test["box"], 0.0)
            self.assertFalse(test["find_box"])


if __name__ == "__main__":
    unittest.main()
