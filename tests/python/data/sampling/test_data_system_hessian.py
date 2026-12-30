# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mixed-system batching must pad Hessian labels as square blocks.

``DeepmdDataSystem.get_batch()`` merges frames from systems with different
atom counts.  A Hessian is a ``(3 * natoms, 3 * natoms)`` matrix, so neither
the non-atomic concatenate nor the atomic flat-prefix copy can pad it: the
former raises on ragged systems and the latter would scatter the rows.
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
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
)

from ....cases.data.columns import (
    write_system,
)
from ...support.sampling import preserve_data_rng as preserve_data_rng

pytestmark = pytest.mark.usefixtures("preserve_data_rng")

NATOMS = (2, 3)
NFRAMES = 2


class TestMixedBatchHessian(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        systems = []
        for natoms in NATOMS:
            dof = 3 * natoms
            columns = {
                "coord": np.arange(NFRAMES * dof).reshape(NFRAMES, dof),
                "box": np.tile(np.eye(3).reshape(9) * 20.0, (NFRAMES, 1)),
                "hessian": np.arange(NFRAMES * dof * dof).reshape(NFRAMES, -1),
            }
            if natoms == NATOMS[0]:
                columns["force"] = np.ones((NFRAMES, dof))
            systems.append(
                write_system(
                    Path(temp.name) / f"sys_{natoms}",
                    np.zeros(natoms, dtype=np.int32),
                    [columns],
                    type_map=["A"],
                )
            )
        self.ds = DeepmdDataSystem(systems, "mixed:2")
        self.ds.add_data_requirements(
            [
                DataRequirementItem("hessian", 1, must=True, special_shape="hessian"),
                DataRequirementItem("force", 3, atomic=True),
            ]
        )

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
                    offset = batch["coord"][frame, 0] * size
                    expected[frame, :size, :size] = (
                        np.arange(size * size).reshape(size, size) + offset
                    )
                np.testing.assert_array_equal(batch["hessian"], expected.reshape(2, -1))


if __name__ == "__main__":
    unittest.main()
