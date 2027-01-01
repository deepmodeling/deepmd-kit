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
from deepmd.execution.runtime.tensor import (
    host_tensor,
)


class NeighborStat(NeighborStatDP):
    """Run neighbor statistics on ``env.DEVICE`` with adaptive batching."""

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
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.auto_batch_size.execute_all(
            self._execute, coord.shape[0], atype.shape[1], coord, atype, cell
        )

    def _execute(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute the operation on env.DEVICE."""
        # Lattice reduction and periodic wrapping require float64 geometry to
        # avoid catastrophic cancellation under DP_INTERFACE_PREC=low.
        minrr2, max_nnei = self.op(
            host_tensor(coord, dtype=torch.float64, device=env.DEVICE),
            host_tensor(atype, dtype=torch.long, device=env.DEVICE),
            (
                host_tensor(cell, dtype=torch.float64, device=env.DEVICE)
                if cell is not None
                else None
            ),
        )
        minrr2 = minrr2.detach().cpu().numpy()
        max_nnei = max_nnei.detach().cpu().numpy()
        return minrr2, max_nnei


class UpdateSel(UpdateSelDP):
    """Resolve neighbor limits with device-batched distance calculations."""

    neighbor_stat = NeighborStat
