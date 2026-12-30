# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from pathlib import (
    Path,
)

import dpdata
import numpy as np

from deepmd.entrypoints.neighbor_stat import (
    neighbor_stat,
)

from ..seed import (
    GLOBAL_SEED,
)


def gen_sys(nframes: int) -> dict:
    rng = np.random.default_rng(GLOBAL_SEED)
    natoms = 27
    data = {}
    X, Y, Z = np.mgrid[0:2:3j, 0:2:3j, 0:2:3j]
    positions = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
    data["coords"] = np.repeat(positions[np.newaxis, :, :], nframes, axis=0)
    data["forces"] = rng.random([nframes, natoms, 3])
    data["cells"] = np.array([3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0]).reshape(
        1, 3, 3
    )
    data["energies"] = rng.random([nframes, 1])
    data["atom_names"] = ["TYPE"]
    data["atom_numbs"] = [27]
    data["atom_types"] = np.repeat(0, 27)
    return data


class TestNeighborStat(unittest.TestCase):
    def test_periodic_neighbors(self) -> None:
        data0 = gen_sys(1)
        sys0 = dpdata.LabeledSystem()
        sys0.data = data0
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        sys0.to_deepmd_npy(directory.name, set_size=1)
        for radius in (0.0, 1.0, 2.0, 4.0):
            rcut = radius + 1e-3  # Avoid the cutoff boundary.
            for mixed_type in (True, False):
                with self.subTest(rcut=rcut, mixed_type=mixed_type):
                    min_nbor_dist, max_nbor_size = neighbor_stat(
                        system=directory.name,
                        rcut=rcut,
                        type_map=["TYPE", "NO_THIS_TYPE"],
                        mixed_type=mixed_type,
                    )
                    upper = np.ceil(rcut) + 1
                    X, Y, Z = np.mgrid[-upper:upper, -upper:upper, -upper:upper]
                    positions = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
                    # distance to (0,0,0)
                    distance = np.linalg.norm(positions, axis=1)
                    expected_neighbors = np.count_nonzero(
                        np.logical_and(distance > 0, distance <= rcut)
                    )
                    self.assertAlmostEqual(min_nbor_dist, 1.0, 6)
                    ret = [expected_neighbors]
                    if not mixed_type:
                        ret.append(0)
                    np.testing.assert_array_equal(max_nbor_size, ret)

    def test_virtual_neighbors(self) -> None:
        """Virtual sites contribute neither centers nor neighbors."""
        with tempfile.TemporaryDirectory() as temporary:
            for periodic in (False, True):
                root = Path(temporary) / str(periodic)
                set_dir = root / "set.000"
                set_dir.mkdir(parents=True)
                np.savetxt(root / "type.raw", [0, 0, 0, 0], fmt="%d")
                (root / "type_map.raw").write_text("TYPE\nSECOND\n")
                if not periodic:
                    (root / "nopbc").touch()
                np.save(
                    set_dir / "coord.npy",
                    np.array([[0, 0, 0, 0, 0, 0, 1, 0, 0, 3, 0, 0]], dtype=float),
                )
                np.save(set_dir / "box.npy", 10.0 * np.eye(3).reshape(1, 9))
                np.save(set_dir / "real_atom_types.npy", [[0, -1, 0, 1]])
                for mixed_type in (False, True):
                    with self.subTest(
                        virtual=True, periodic=periodic, mixed=mixed_type
                    ):
                        distance, neighbors = neighbor_stat(
                            system=str(root),
                            rcut=1.1,
                            type_map=["TYPE", "SECOND"],
                            mixed_type=mixed_type,
                        )
                        self.assertAlmostEqual(distance, 1.0)
                        np.testing.assert_array_equal(
                            neighbors, [1] if mixed_type else [1, 0]
                        )
