# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mixed-system batching must pad Hessian labels as square blocks.

``DeepmdDataSystem.get_batch()`` merges frames from systems with different
atom counts.  A Hessian is a ``(3 * natoms, 3 * natoms)`` matrix, so neither
the non-atomic concatenate nor the atomic flat-prefix copy can pad it: the
former raises on ragged systems and the latter would scatter the rows.
"""

import shutil
import tempfile
import unittest
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np

from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.utils import random as dp_random

NATOMS = (2, 3)
NFRAMES = 2
# One constant per system, so a mis-scattered block is visible as a stray value.
HESSIAN_VALUES = (1.0, 2.0)


def _write_system(root: Path, natoms: int, value: float) -> None:
    """Write a one-set system whose Hessian is a constant square block."""
    root.mkdir(parents=True)
    (root / "type.raw").write_text("\n".join(["0"] * natoms) + "\n")
    (root / "type_map.raw").write_text("A\n")
    set_dir = root / "set.000"
    set_dir.mkdir()
    rng = np.random.default_rng(natoms)
    np.save(set_dir / "coord.npy", rng.random((NFRAMES, natoms * 3)))
    np.save(set_dir / "box.npy", np.tile(np.eye(3).reshape(9) * 20.0, (NFRAMES, 1)))
    np.save(set_dir / "energy.npy", rng.random((NFRAMES, 1)))
    dof = natoms * 3
    np.save(
        set_dir / "hessian.npy",
        np.full((NFRAMES, dof * dof), value, dtype=np.float64),
    )


class TestMixedBatchHessian(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp())
        systems = []
        for natoms, value in zip(NATOMS, HESSIAN_VALUES, strict=True):
            path = self.tmpdir / f"sys_{natoms}"
            _write_system(path, natoms, value)
            if natoms == NATOMS[0]:
                np.save(path / "set.000/force.npy", np.ones((NFRAMES, natoms * 3)))
            systems.append(str(path))
        self.ds = DeepmdDataSystem(systems, "mixed:2", 1)
        self.ds.add_data_requirements(
            [
                DataRequirementItem("energy", 1, must=True, high_prec=True),
                DataRequirementItem("hessian", 1, must=True, special_shape="hessian"),
                DataRequirementItem("force", 3, atomic=True),
            ]
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_mixed_batch_embeds_each_hessian_block(self) -> None:
        """Square padding and label availability follow the sampled order."""
        for order in ((0, 1), (1, 0), (0, 0), (1, 1)):
            with (
                self.subTest(order=order),
                patch.object(dp_random, "choice", side_effect=order),
            ):
                batch = self.ds.get_batch()
                sizes = np.asarray(NATOMS)[list(order)]
                valid = sizes == NATOMS[0]
                np.testing.assert_array_equal(batch["find_force"], valid)
                if order[0] == order[1]:
                    self.assertIsInstance(batch["find_force"], np.float32)
                np.testing.assert_array_equal(batch["real_natoms_vec"][:, 0], sizes)
                dof = 3 * sizes.max()
                expected = np.zeros((len(order), dof, dof))
                for frame, source in enumerate(order):
                    size = 3 * NATOMS[source]
                    expected[frame, :size, :size] = HESSIAN_VALUES[source]
                np.testing.assert_array_equal(batch["hessian"], expected.reshape(2, -1))


if __name__ == "__main__":
    unittest.main()
