# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor selection inputs with frame-dependent cells and types."""

from pathlib import (
    Path,
)

import numpy as np


def write_neighbor_batches(path: Path, pbc: bool = True) -> None:
    """Write two sets with the shortest pair in the final partial batch."""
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
        if index == 1:
            coords[-1, 1] = coords[-1, 0] + [0.03125, 0, 0]
        types = np.tile([0, 1, 0, 1], (nframes, 1))
        types[1::2] = [1, 0, 1, 0]
        np.save(directory / "coord.npy", coords.reshape(nframes, -1))
        np.save(directory / "box.npy", cells.reshape(nframes, 9))
        np.save(directory / "real_atom_types.npy", types)
