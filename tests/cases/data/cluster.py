# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared gas-phase inputs for DPA4 descriptor and graph tests."""

import numpy as np


def build_neighbor_list_np(coord: np.ndarray, rcut: float, nnei: int) -> np.ndarray:
    """Build a padded, distance-sorted gas-phase neighbor list."""
    nf, nloc, _ = coord.shape
    nlist = -np.ones((nf, nloc, nnei), dtype=np.int64)
    for f in range(nf):
        dist = np.linalg.norm(coord[f][:, None, :] - coord[f][None, :, :], axis=-1)
        for i in range(nloc):
            neighbors = [
                (dist[i, j], j) for j in range(nloc) if j != i and dist[i, j] < rcut
            ]
            neighbors.sort()
            for slot, (_, j) in enumerate(neighbors[:nnei]):
                nlist[f, i, slot] = j
    return nlist


def make_inputs(
    seed: int = 5,
    nf: int = 2,
    nloc: int = 6,
    rcut: float = 4.0,
    nnei: int = 8,
    ntypes: int = 3,
    extent: float = 3.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, extent, size=(nf, nloc, 3))
    atype = rng.integers(0, ntypes, size=(nf, nloc))
    nlist = build_neighbor_list_np(coord, rcut, nnei)
    return coord, atype, nlist
