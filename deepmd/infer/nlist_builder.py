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
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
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
        sel = self.sel
        mixed_types = self.mixed_types
        nsel = sum(sel)
        natoms = positions.shape[0]
        cell_3x3 = (
            np.zeros((3, 3), dtype=np.float64) if cell is None else cell.reshape(3, 3)
        )
        pbc = np.repeat(cell is not None, 3)
        # ASE permits each endpoint to move by one skin before rebuilding.
        # A scalar cutoff bounds the pair distance directly, whereas ASE
        # adds the two radii for per-atom cutoffs. Its search uses strict <.
        rcut = self.rcut if candidate_radius is None else candidate_radius
        radius = np.nextafter(rcut + 2 * nl.skin, np.inf)
        if np.isscalar(nl.cutoffs):
            covers_model = nl.cutoffs >= radius
        else:
            covers_model = len(nl.cutoffs) == natoms and np.all(
                nl.cutoffs >= radius / 2
            )
        # ASE update checks cell and displacement only, and assumes a
        # nonempty set of atoms with the same shape as the cached positions.
        if (
            not nl.bothways
            or nl.self_interaction
            or not nl.nupdates
            or not natoms
            or nl.positions.shape != positions.shape
            or not covers_model
        ):
            nl.bothways = True
            nl.self_interaction = False
            if not covers_model:
                nl.cutoffs = radius
            nl.build(pbc, cell_3x3, positions)
        else:
            nl.update(pbc, cell_3x3, positions)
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

        # Virtual atoms cannot occupy a slot before distance truncation.
        valid &= atype[:, None] >= 0
        valid &= extended_atype[lookup] >= 0
        valid &= dists <= rcut
        if candidate_radius is not None:
            dense_idx[~valid] = -1
            return extended_coord, extended_atype, dense_idx, mapping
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
