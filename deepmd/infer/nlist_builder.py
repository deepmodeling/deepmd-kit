# SPDX-License-Identifier: LGPL-3.0-or-later
"""Extended coordinates and padded neighbor lists for inference."""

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
from deepmd.dpmodel.utils.exclude_mask import (
    PairExcludeMask,
)
from deepmd.dpmodel.utils.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.utils.nlist import (
    apply_pair_exclusion_nlist,
    build_neighbor_list,
    extend_coord_with_ghosts,
    nlist_distinguish_types,
)
from deepmd.dpmodel.utils.region import (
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pad the ghost atoms of the individual ASE frames to a common extent."""
        nl.bothways = True
        nl.self_interaction = False
        frames = [
            self._ase_frame(
                nl, coord, None if cells is None else cells[i], atom_types[i]
            )
            for i, coord in enumerate(coords)
        ]
        shape = (len(frames), max(len(frame[0]) for frame in frames))
        positions = np.zeros((*shape, 3), dtype=frames[0][0].dtype)
        types = np.full(shape, -1, dtype=atom_types.dtype)
        mappings = np.zeros(shape, dtype=np.int32)
        for i, (pos, species, _, mapping) in enumerate(frames):
            n = len(pos)
            positions[i, :n] = pos
            types[i, :n] = species
            mappings[i, :n] = mapping
        nlist = np.stack([frame[2] for frame in frames])
        nlist = apply_pair_exclusion_nlist(nlist, types, self.pair_excl)
        return positions, types, nlist, mappings

    def _ase_frame(
        self,
        nl: "ase.neighborlist.NewPrimitiveNeighborList",
        positions: np.ndarray,
        cell: np.ndarray | None,
        atype: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Map out-of-cell neighbors to explicit periodic images."""
        sel = self.sel
        mixed_types = self.mixed_types
        nsel = sum(sel)
        natoms = positions.shape[0]
        cell_3x3 = (
            np.zeros((3, 3), dtype=np.float64) if cell is None else cell.reshape(3, 3)
        )
        nl.update(np.repeat(cell is not None, 3), cell_3x3, positions)
        first_neigh = nl.first_neigh
        pair_second = nl.pair_second
        offset_vec = nl.offset_vec

        # Identify ghost atoms (out-of-box neighbors)
        out_mask = np.any(offset_vec != 0, axis=1)
        out_idx = pair_second[out_mask]
        out_offset = offset_vec[out_mask]
        out_coords = positions[out_idx] + out_offset.dot(cell_3x3)
        out_atype = atype[out_idx]

        nloc = natoms
        nghost = out_idx.size

        # Extended arrays (no leading frame dimension)
        extended_coord = np.concatenate((positions, out_coords), axis=0)
        extended_atype = np.concatenate((atype, out_atype))
        mapping = np.concatenate(
            (np.arange(nloc, dtype=np.int32), out_idx.astype(np.int32))
        )

        # Remap neighbor indices: ghost atoms get new indices [nloc, nloc+nghost)
        ghost_remap = pair_second.copy()
        ghost_remap[out_mask] = np.arange(nloc, nloc + nghost, dtype=np.int64)

        # Build nlist: vectorized CSR-to-dense conversion
        rcut = self.rcut
        counts = np.diff(first_neigh)
        max_nn = int(counts.max()) if counts.size > 0 else 0

        # CSR to dense: (nloc, max_nn) neighbor index array, padded with -1
        col_idx = np.arange(len(ghost_remap), dtype=np.int64) - np.repeat(
            first_neigh[:-1], counts
        )
        row_idx = np.repeat(np.arange(nloc, dtype=np.int64), counts)
        dense_idx = np.full((nloc, max_nn), -1, dtype=np.int64)
        dense_idx[row_idx, col_idx] = ghost_remap

        # Compute all distances at once
        valid = dense_idx >= 0
        lookup = np.where(valid, dense_idx, 0)
        neigh_coords = extended_coord[lookup]  # (nloc, max_nn, 3)
        dists = np.linalg.norm(
            neigh_coords - positions[:, None, :], axis=-1
        )  # (nloc, max_nn)

        # Mask invalid and out-of-range, sort by distance
        valid &= dists <= rcut
        dists = np.where(valid, dists, np.inf)
        order = np.argsort(dists, axis=-1)
        sorted_idx = np.take_along_axis(dense_idx, order, axis=-1)
        sorted_valid = np.take_along_axis(valid, order, axis=-1)

        # Take first nsel neighbors, pad if fewer than nsel
        if max_nn >= nsel:
            nlist = sorted_idx[:, :nsel]
            nlist = np.where(sorted_valid[:, :nsel], nlist, -1)
        else:
            nlist = np.full((nloc, nsel), -1, dtype=np.int64)
            nlist[:, :max_nn] = np.where(sorted_valid, sorted_idx, -1)

        if not mixed_types:
            # nlist_distinguish_types expects (nframes, nloc, nsel)
            nlist = nlist_distinguish_types(
                nlist[None],
                extended_atype[None],
                sel,
            )[0]

        return extended_coord, extended_atype, nlist, mapping
