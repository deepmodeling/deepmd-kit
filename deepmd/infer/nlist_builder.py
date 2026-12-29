# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor search, image positions and distance ranking for inference."""

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    rank_candidate_rows,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
    build_neighbor_list,
    extend_coord_with_ghosts,
    nlist_distinguish_types,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)

if TYPE_CHECKING:
    import ase.neighborlist


@dataclass(frozen=True)
class DenseNeighborList:
    """Build the extended-coordinate inputs shared by dense model lowers."""

    rcut: float
    sel: list[int]
    mixed_types: bool
    pair_excl: PairExcludeMask | None = None
    strategy: NeighborList | None = None

    def build_native(
        self,
        coords: Array,
        cells: Array | None,
        atom_types: Array,
    ) -> tuple[Array, Array, Array, Array]:
        """Build a dense neighbor list on the input array's device."""
        nframes, natoms = coords.shape[:2]
        if self.strategy is not None:
            extended_coord, extended_atype, nlist, mapping = self.strategy.build(
                coords, atom_types, cells, self.rcut, self.sel, pair_excl=self.pair_excl
            )
            if not self.mixed_types:
                nlist = nlist_distinguish_types(nlist, extended_atype, self.sel)
            return extended_coord, extended_atype, nlist, mapping

        if cells is not None:
            coords = normalize_coord(coords, cells.reshape(nframes, 3, 3))
        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coords,
            atom_types,
            cells,
            self.rcut,
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            natoms,
            self.rcut,
            self.sel,
            distinguish_types=not self.mixed_types,
            pair_excl=self.pair_excl,
        )
        return extended_coord.reshape(nframes, -1, 3), extended_atype, nlist, mapping

    def build_ase(
        self,
        nl: "ase.neighborlist.NewPrimitiveNeighborList",
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        *,
        candidate_radius: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pad ASE images and neighbor rows to a common extent.

        A candidate radius requests every real neighbor within that radius.
        Virtual-site expansion then performs selection and pair exclusion.
        """
        frames = [
            self._ase_frame(
                nl,
                coord,
                None if cells is None else cells[i],
                atom_types[i],
                candidate_radius,
            )
            for i, coord in enumerate(coords)
        ]
        shape = (len(frames), max(len(frame[0]) for frame in frames))
        positions = np.zeros((*shape, 3), dtype=frames[0][0].dtype)
        types = np.full(shape, -1, dtype=atom_types.dtype)
        mappings = np.zeros(shape, dtype=np.int32)
        width = max(sum(self.sel), max(frame[2].shape[1] for frame in frames))
        nlist = np.full((*atom_types.shape, width), -1, dtype=np.int64)
        for i, (pos, species, neighbors, mapping) in enumerate(frames):
            n = len(pos)
            positions[i, :n] = pos
            types[i, :n] = species
            mappings[i, :n] = mapping
            nlist[i, :, : neighbors.shape[1]] = neighbors
        if candidate_radius is None:
            nlist = apply_pair_exclusion_nlist(nlist, types, self.pair_excl)
        return positions, types, nlist, mappings

    def _ase_frame(
        self,
        nl: "ase.neighborlist.NewPrimitiveNeighborList",
        positions: np.ndarray,
        cell: np.ndarray | None,
        atype: np.ndarray,
        candidate_radius: float | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Map out-of-cell neighbors to explicit periodic images."""
        rcut = self.rcut if candidate_radius is None else candidate_radius
        dst, src, images, shifted, distance = ase_candidates(
            nl, positions, atype, cell, rcut
        )
        nloc = positions.shape[0]
        ghost = src[shifted]
        extended_coord = np.concatenate((positions, images[shifted]))
        extended_atype = np.concatenate((atype, atype[ghost]))
        mapping = np.concatenate(
            (np.arange(nloc, dtype=np.int32), ghost.astype(np.int32))
        )
        image = src.copy()
        image[shifted] = np.arange(nloc, len(extended_coord), dtype=np.int64)

        counts = np.bincount(dst, minlength=nloc)
        if candidate_radius is not None:
            # Site expansion consumes ASE row positions before any selection.
            width = int(counts.max(initial=0))
            nlist = np.full((nloc, width), -1, dtype=np.int64)
            starts = counts.cumsum() - counts
            column = np.arange(len(src), dtype=np.int64) - starts[dst]
            nlist[dst, column] = np.where(np.isfinite(distance), image, -1)
            return extended_coord, extended_atype, nlist, mapping

        limit = sum(self.sel)
        ids, slot = rank_candidate_rows(distance, counts, limit, rcut)
        nlist = np.full((nloc, limit), -1, dtype=np.int64)
        nlist[dst[ids], slot] = image[ids]
        if not self.mixed_types:
            nlist = nlist_distinguish_types(
                nlist[None], extended_atype[None], self.sel
            )[0]
        return extended_coord, extended_atype, nlist, mapping


def ase_candidates(
    nl: "ase.neighborlist.NewPrimitiveNeighborList",
    positions: np.ndarray,
    atype: np.ndarray,
    cell: np.ndarray | None,
    rcut: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refresh one frame's ASE pairs and measure their current distances.

    Returns
    -------
    dst, src, images, shifted, distance
        Center indices, local neighbor indices, periodic source coordinates,
        image flags and search distances in ASE order within each row. Phantom and
        out-of-cutoff candidates have infinite distance. Keeping their
        positions preserves the row width used to resolve distance ties.
    """
    natoms = positions.shape[0]
    cell_3x3 = (
        np.zeros((3, 3), dtype=np.float64) if cell is None else cell.reshape(3, 3)
    )
    pbc = np.repeat(cell is not None, 3)
    # ASE permits each endpoint to move by one skin before rebuilding.
    # A scalar cutoff bounds the pair distance directly, whereas ASE
    # adds the two radii for per-atom cutoffs. Its search uses strict <.
    radius = np.nextafter(rcut + 2 * nl.skin, np.inf)
    if np.isscalar(nl.cutoffs):
        covers_model = nl.cutoffs >= radius
    else:
        covers_model = len(nl.cutoffs) == natoms and np.all(nl.cutoffs >= radius / 2)
    # ASE update checks cell and displacement only, and assumes a
    # nonempty set of atoms with the same shape as the cached positions.
    if (
        not nl.bothways
        or nl.self_interaction
        or nl.use_scaled_positions
        or not nl.nupdates
        or not natoms
        or nl.positions.shape != positions.shape
        or not covers_model
    ):
        nl.bothways = True
        nl.self_interaction = False
        # Inference supplies Cartesian positions and tracks motion in angstrom.
        nl.use_scaled_positions = False
        if not covers_model:
            nl.cutoffs = radius
        nl.build(pbc, cell_3x3, positions)
    else:
        nl.update(pbc, cell_3x3, positions)

    dst, src, shifts = nl.pair_first, nl.pair_second, nl.offset_vec
    # ASE's sorted pair key can interleave centers when the pair count is
    # smaller than the atom count. Preserve each row's original tie order.
    if np.any(dst[1:] < dst[:-1]):
        order = np.argsort(dst, kind="stable")
        dst, src, shifts = dst[order], src[order], shifts[order]
    shifted = np.any(shifts != 0, axis=1)
    offset = shifts[shifted].dot(cell_3x3)
    images = positions[src].astype(np.result_type(positions, offset), copy=False)
    images[shifted] += offset
    distance = np.linalg.norm(images - positions[dst], axis=-1)
    valid = (atype[dst] >= 0) & (atype[src] >= 0) & (distance <= rcut)
    distance[~valid] = np.inf
    return dst, src, images, shifted, distance
