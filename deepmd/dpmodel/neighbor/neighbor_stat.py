# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor counts and closest pair distances over bounded batches of frames."""

from __future__ import (
    annotations,
)

import logging
import math
import os
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    to_face_distance,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.data.system import (
        DeepmdDataSystem,
    )
    from deepmd.dpmodel.array_api import (
        Array,
    )

log = logging.getLogger(__name__)


def iter_neighbor_stat_batches(
    data: DeepmdDataSystem,
    rcut: float,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str, np.ndarray | None]]:
    """Yield aligned frame batches for neighbor statistics.

    ``DP_NEIGHBOR_STAT_BATCH_SIZE`` limits the number of frames handed to a
    distance calculation (default: 8), independently of training/inference
    batch sizes. Validate it before loading any sets. This bounds the large
    pair-distance intermediates, not the input: ``_load_set`` still loads a
    complete set into host memory.

    Periodic-image bounds are computed once from all cells in each set.
    Reuse these bounds in every batch, including OOM retries, so that each
    frame has exactly the same image candidates as a full-set calculation.
    """
    value = os.environ.get("DP_NEIGHBOR_STAT_BATCH_SIZE", "8")
    try:
        batch_size = int(value)
    except ValueError as exc:
        raise ValueError(
            "DP_NEIGHBOR_STAT_BATCH_SIZE must be a positive integer"
        ) from exc
    if batch_size < 1:
        raise ValueError("DP_NEIGHBOR_STAT_BATCH_SIZE must be a positive integer")
    for data_set in data.data_systems:
        for set_path in data_set.dirs:
            arrays = data_set._load_set(set_path)
            coord, atype = arrays["coord"], arrays["type"]
            cell = arrays["box"] if data_set.pbc else None
            nbuff = None
            if cell is not None:
                to_face = to_face_distance(cell.reshape(-1, 3, 3))
                nbuff = np.max(np.ceil(rcut / to_face).astype(np.int64), axis=0)
            for start in range(0, coord.shape[0], batch_size):
                frames = slice(start, start + batch_size)
                yield (
                    coord[frames],
                    atype[frames],
                    cell[frames] if cell is not None else None,
                    str(set_path),
                    nbuff,
                )


class NeighborStatOP(NativeOP):
    """Compute per-frame neighbor statistics in the input array namespace.

    Parameters
    ----------
    ntypes
        The number of atom types.
    rcut
        The cutoff radius in Å.
    mixed_types : bool
        If True, treat all types as a single type.
    """

    def __init__(
        self,
        ntypes: int,
        rcut: float,
        mixed_types: bool,
    ) -> None:
        self.rcut = rcut
        self.ntypes = ntypes
        self.mixed_types = mixed_types

    def call(
        self,
        coord: Array,
        atype: Array,
        cell: Array | None,
        nbuff: Array | None = None,
    ) -> tuple[Array, Array]:
        """Find the nearest real neighbor and the maximum neighbor counts.

        Parameters
        ----------
        coord
            The coordinates of atoms.
        atype
            The atom types.
        cell
            The cell.
        nbuff
            Optional integer periodic-image bounds of shape [3]. Pass the
            full-set bounds when calculating a subset of its frames.

        Returns
        -------
        Array
            The minimum squared distance per center, with shape (nf, nloc).
        Array
            The maximum neighbor count per frame and type, with shape
            (nf, ntypes), or (nf, 1) for mixed types.
        """
        xp = array_api_compat.array_namespace(coord, atype)
        nframes = coord.shape[0]
        coord = xp.reshape(coord, (nframes, -1, 3))
        nloc = coord.shape[1]
        coord = xp.reshape(coord, (nframes, nloc * 3))
        extend_coord, extend_atype, _ = extend_coord_with_ghosts(
            coord, atype, cell, self.rcut, nbuff=nbuff
        )

        coord1 = xp.reshape(extend_coord, (nframes, -1))
        nall = coord1.shape[1] // 3
        coord0 = coord1[:, : nloc * 3]
        diff = (
            xp.reshape(coord1, (nframes, -1, 3))[:, None, :, :]
            - xp.reshape(coord0, (nframes, -1, 3))[:, :, None, :]
        )
        assert list(diff.shape) == [nframes, nloc, nall, 3]
        # A valid statistics pair must contain two real atoms.  In particular,
        # virtual centers must not contribute an artificially large neighbor row,
        # and virtual neighbors must not drive the minimum distance to zero.
        self_pair = xp.eye(
            nloc, nall, dtype=xp.bool, device=array_api_compat.device(diff)
        )
        real_center = atype >= 0
        real_neighbor = extend_atype >= 0
        valid_pair = (
            ~self_pair[None, :, :] & real_center[:, :, None] & real_neighbor[:, None, :]
        )
        rr2 = xp.sum(xp.square(diff), axis=-1)
        rr2 = xp.where(valid_pair, rr2, xp.full_like(rr2, xp.inf))
        min_rr2 = xp.min(rr2, axis=-1)
        # count the number of neighbors
        within_rcut = valid_pair & (rr2 < self.rcut**2)
        if not self.mixed_types:
            nneis = []
            for ii in range(self.ntypes):
                nneis.append(
                    xp.sum(
                        xp.astype(
                            within_rcut & (extend_atype == ii)[:, None, :],
                            extend_atype.dtype,
                        ),
                        axis=-1,
                    )
                )
            nnei = xp.stack(nneis, axis=-1)
        else:
            # Array API reductions accept numeric rather than boolean inputs.
            nnei = xp.sum(xp.astype(within_rcut, extend_atype.dtype), axis=-1)
            nnei = xp.reshape(nnei, (nframes, nloc, 1))
        max_nnei = xp.max(nnei, axis=1)
        return min_rr2, max_nnei


class NeighborStat:
    """Reduce neighbor counts and distances across all frames in a data system.

    Parameters
    ----------
    ntypes : int
        Number of atom types.
    rcut : float
        Cutoff radius in Å.
    mixed_type : bool, optional
        Count neighbors of all types together.
    """

    def __init__(
        self,
        ntypes: int,
        rcut: float,
        mixed_type: bool = False,
    ) -> None:
        self.rcut = rcut
        self.ntypes = ntypes
        self.mixed_type = mixed_type
        self.op = NeighborStatOP(ntypes, rcut, mixed_type)

    def _evaluate_batch(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
        nbuff: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.op(coord, atype, cell, nbuff)

    def iterator(
        self, data: DeepmdDataSystem
    ) -> Iterator[tuple[np.ndarray, float, str]]:
        """Yield the maximum counts, minimum squared distance and path per batch."""
        for coord, atype, cell, set_path, nbuff in iter_neighbor_stat_batches(
            data, self.rcut
        ):
            minrr2, max_nnei = self._evaluate_batch(coord, atype, cell, nbuff)
            yield np.max(max_nnei, axis=0), np.min(minrr2), set_path

    def get_stat(self, data: DeepmdDataSystem) -> tuple[float, np.ndarray]:
        """Return the minimum distance in Å and maximum neighbor counts.

        The distance is capped at 10 Å, including for an isolated atom.
        Counts are per type unless all types are counted together.
        """
        min_distance_sq = 100.0
        max_nbor_size = np.zeros(1 if self.mixed_type else self.ntypes, dtype=int)
        for counts, distance_sq, path in self.iterator(data):
            if np.isinf(distance_sq):
                log.warning(
                    f"Atoms with no neighbors found in {path}. Please make sure it's what you expected."
                )
            if distance_sq == 0.0:
                raise RuntimeError(
                    f"Some atoms are overlapping in {path}. Please check your"
                    " training data to remove duplicated atoms."
                )
            min_distance_sq = min(min_distance_sq, distance_sq)
            max_nbor_size = np.maximum(counts, max_nbor_size)

        min_nbor_dist = math.sqrt(min_distance_sq)
        log.info(
            f"Neighbor statistics: training data with minimal neighbor distance: {min_nbor_dist:f}"
        )
        log.info(
            f"Neighbor statistics: training data with maximum neighbor size: {max_nbor_size!s} (cutoff radius: {self.rcut:f})"
        )
        return min_nbor_dist, max_nbor_size
