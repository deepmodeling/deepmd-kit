# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np

from deepmd.data.array.system import (
    DeepmdDataSystem,
)


def make_data(path: Path, pbc: bool = True) -> DeepmdDataSystem:
    """Two sets, mixed atom types, varying tilted cells, and a short tail."""
    path.mkdir()
    (path / "type.raw").write_text("0 1 0 1\n")
    (path / "type_map.raw").write_text("A B\n")
    if not pbc:
        (path / "nopbc").touch()
    rng = np.random.default_rng(20261117)
    for index, nframes in enumerate((11, 6)):
        directory = path / f"set.{index:03d}"
        directory.mkdir()
        cells = np.array(
            [
                [[2.5 + f * 0.1, 0, 0], [0.3, 3.0, 0], [0.1, 0.2, 3.5]]
                for f in range(nframes)
            ]
        )
        coords = rng.random((nframes, 4, 3)) @ cells
        # Put the global shortest pair in the final partial batch.
        if index == 1:
            coords[-1, 1] = coords[-1, 0] + [0.03125, 0, 0]
        types = np.tile([0, 1, 0, 1], (nframes, 1))
        types[1::2] = [1, 0, 1, 0]
        np.save(directory / "coord.npy", coords.reshape(nframes, -1))
        np.save(directory / "box.npy", cells.reshape(nframes, 9))
        np.save(directory / "real_atom_types.npy", types)
    return DeepmdDataSystem(
        systems=[str(path)],
        batch_size=1,
        test_size=1,
        type_map=["A", "B"],
    )


# These cells have bounds [1, 1, 1] and [3, 1, 1], respectively, at rcut=1/64.
SKEW_CELL = np.array([[1, 0, 0], [2, 0.125, 0], [0, 0, 8]], dtype=np.float64)


WIDE_IMAGE_CELL = np.array([[1, 0, 0], [129, 1, 0], [0, 0, 8]], dtype=np.float64)


def make_periodic_counterexample(
    path: Path, case: str, reverse: bool = False
) -> tuple[DeepmdDataSystem, float]:
    """Nine frames whose full-set image range differs from their first eight.

    In the skew case, image (-2, 1, 0) of SKEW_CELL has length 1/8,
    outside rcut. In the unwrapped case, image (-2, 0, 0) brings the
    second type-0 atom to distance 1/8, inside rcut. The last frame
    supplies the image range needed to find these pairs in the first eight.
    """
    if case == "skew":
        rcut = 1 / 64
        coord = np.zeros((9, 1, 3))
        cell = np.stack([SKEW_CELL] * 8 + [WIDE_IMAGE_CELL])
        atype = np.zeros((9, 1), dtype=np.int32)
    else:
        assert case == "unwrapped"
        rcut = 0.25
        coord = np.tile(np.array([[0.0, 0.0, 0.0], [8.125, 0.0, 0.0]]), (9, 1, 1))
        coord[-1] = [[0, 0, 0], [0, 2, 0]]
        cell = np.tile(np.eye(3) * 4, (9, 1, 1))
        cell[-1] = np.diag([0.125, 4, 4])
        atype = np.zeros((9, 2), dtype=np.int32)
        atype[-1] = 1
    if reverse:
        coord, cell, atype = coord[::-1], cell[::-1], atype[::-1]
    path.mkdir()
    (path / "type.raw").write_text(" ".join(["0"] * atype.shape[1]) + "\n")
    (path / "type_map.raw").write_text("A B\n")
    subset = path / "set.000"
    subset.mkdir()
    np.save(subset / "coord.npy", coord.reshape(9, -1))
    np.save(subset / "box.npy", cell.reshape(9, 9))
    np.save(subset / "real_atom_types.npy", atype)
    return DeepmdDataSystem(
        systems=[str(path)],
        batch_size=1,
        test_size=1,
        type_map=["A", "B"],
    ), rcut
