# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
)

import array_api_compat
import numpy as np

from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.statistics import NeighborStat as BaseNeighborStat
from deepmd.dpmodel.neighbor.statistics import (
    iter_neighbor_stat_batches,
)


class NeighborStatOP(NativeOP):
    """Class for getting neighbor statistics data information.

    Parameters
    ----------
    ntypes
        The num of atom types
    rcut
        The cut-off radius
    mixed_types : bool, optional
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
        """Calculate the neareest neighbor distance between atoms, maximum nbor size of
        atoms and the output data range of the environment matrix.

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
        float
            The minimal squared distance between two atoms
        np.ndarray
            The maximal number of neighbors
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


class NeighborStat(BaseNeighborStat):
    """Neighbor statistics using pure NumPy.

    Parameters
    ----------
    ntypes : int
        The num of atom types
    rcut : float
        The cut-off radius
    mixed_type : bool, optional, default=False
        Treat all types as a single type.
    """

    def __init__(
        self,
        ntypes: int,
        rcut: float,
        mixed_type: bool = False,
    ) -> None:
        super().__init__(ntypes, rcut, mixed_type)
        self.op = NeighborStatOP(ntypes, rcut, mixed_type)

    def iterator(
        self, data: DeepmdDataSystem
    ) -> Iterator[tuple[np.ndarray, float, str]]:
        """Abstract method for producing data.

        Yields
        ------
        np.ndarray
            The maximal number of neighbors
        float
            The squared minimal distance between two atoms
        str
            The directory of the data system
        """
        for coord, atype, cell, set_path, nbuff in iter_neighbor_stat_batches(
            data, self.rcut
        ):
            minrr2, max_nnei = self.op(coord, atype, cell, nbuff)
            yield np.max(max_nnei, axis=0), np.min(minrr2), set_path
