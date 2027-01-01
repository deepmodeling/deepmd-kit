# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
)

import numpy as np
import torch

from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.neighbor.neighbor_stat import NeighborStatOP as NeighborStatOPDP
from deepmd.dpmodel.neighbor.statistics import NeighborStat as BaseNeighborStat
from deepmd.dpmodel.neighbor.statistics import (
    iter_neighbor_stat_batches,
)
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.infer.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)


@torch_module
class NeighborStatOP(NeighborStatOPDP):
    pass


class NeighborStat(BaseNeighborStat):
    """Neighbor statistics using torch on env.DEVICE.

    The statistics are evaluated one frame batch at a time. The intermediate
    tensor is of shape ``[nframes, nloc, nall, 3]``, so processing a whole set
    at once needs hundreds of GiB for a large set; :class:`AutoBatchSize`
    keeps the batch within the available device memory, as the PyTorch,
    Paddle, JAX and TensorFlow backends already do.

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
        self.auto_batch_size = AutoBatchSize()

    def iterator(
        self, data: DeepmdDataSystem
    ) -> Iterator[tuple[np.ndarray, float, str]]:
        """Produce neighbor statistics for each data set.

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
            # Keep automatic OOM recovery inside the frame cap. Reduce each
            # bounded chunk immediately instead of accumulating a whole set.
            minrr2, max_nnei = self.auto_batch_size.execute_all(
                self._execute,
                coord.shape[0],
                atype.shape[1],
                coord,
                atype,
                cell,
                # A 1-D array is shared, not frame-sliced, by execute_all.
                nbuff,
            )
            yield np.max(max_nnei, axis=0), np.min(minrr2), set_path

    def _execute(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
        nbuff: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute the operation on env.DEVICE."""
        minrr2, max_nnei = self.op(
            torch.from_numpy(coord).to(
                device=env.DEVICE, dtype=GLOBAL_PT_FLOAT_PRECISION
            ),
            torch.from_numpy(atype).to(device=env.DEVICE, dtype=torch.long),
            (
                torch.from_numpy(cell).to(
                    device=env.DEVICE, dtype=GLOBAL_PT_FLOAT_PRECISION
                )
                if cell is not None
                else None
            ),
            (
                torch.from_numpy(nbuff).to(device=env.DEVICE, dtype=torch.long)
                if nbuff is not None
                else None
            ),
        )
        minrr2 = minrr2.detach().cpu().numpy()
        max_nnei = max_nnei.detach().cpu().numpy()
        return minrr2, max_nnei
