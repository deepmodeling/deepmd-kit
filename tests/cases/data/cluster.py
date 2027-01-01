# SPDX-License-Identifier: LGPL-3.0-or-later
"""Nonperiodic clusters of real atoms and distance-ranked slots."""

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


def descriptor_cluster(
    seed: int, n_atoms: int, nsel: int, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample one two-species cluster and return its distance-ranked neighbor list."""
    coord, atype, nlist = make_inputs(
        seed=seed, nf=1, nloc=n_atoms, rcut=rcut, nnei=nsel, ntypes=2, extent=3.2
    )
    return coord.reshape(1, -1), atype, nlist


def five_atom_cluster() -> tuple[np.ndarray, np.ndarray]:
    """Return fresh coordinates in Å and element indices for a five-site cluster."""
    coord = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [1.1, 0.2, -0.1],
                [-0.4, 0.9, 0.3],
                [0.2, -0.5, 1.2],
                [-0.7, -0.3, -0.8],
            ]
        ],
        dtype=np.float64,
    )
    atype = np.array([[0, 1, 0, 1, 0]], dtype=np.int64)
    return coord, atype
