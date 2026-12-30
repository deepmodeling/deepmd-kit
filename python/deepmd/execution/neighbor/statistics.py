# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device execution and memory management for neighbor statistics."""

import numpy as np
import torch

from deepmd.dpmodel.neighbor.neighbor_stat import NeighborStat as NeighborStatDP
from deepmd.dpmodel.neighbor.update_sel import UpdateSel as UpdateSelDP
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.batch_size import (
    AutoBatchSize,
)
from deepmd.execution.runtime.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)


class NeighborStat(NeighborStatDP):
    """Limit the dense (nframes, nloc, nall, 3) displacement tensor to device memory."""

    def __init__(
        self,
        ntypes: int,
        rcut: float,
        mixed_type: bool = False,
    ) -> None:
        super().__init__(ntypes, rcut, mixed_type)
        self.auto_batch_size = AutoBatchSize()

    def _evaluate_batch(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
        nbuff: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        # A one-dimensional image bound is shared across all frame slices,
        # including those retried after an allocation failure.
        return self.auto_batch_size.execute_all(
            self._execute, coord.shape[0], atype.shape[1], coord, atype, cell, nbuff
        )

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


class UpdateSel(UpdateSelDP):
    """Resolve neighbor limits with device-batched distance calculations."""

    neighbor_stat = NeighborStat
