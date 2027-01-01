# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.atomistic.neighbors import (
    NeighborList,
    SelectedSlots,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    build_batch_graph,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    import torch

    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


@dataclass
class FixedNeighbors(NeighborList):
    """Supply the same image coordinates, selected slots and owners on either device."""

    positions: np.ndarray
    types: np.ndarray
    slots: np.ndarray
    owners: np.ndarray
    selected: bool = True

    def build(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        rcut: float,
        sel: list[int],
        **kwargs: Any,
    ) -> tuple[Array, Array, Array, Array]:
        xp = array_api_compat.array_namespace(coord)
        device = array_api_compat.device(coord)
        rows = (
            xp.asarray(self.positions, dtype=coord.dtype, device=device),
            xp.asarray(self.types, device=device),
            xp.asarray(np.ascontiguousarray(self.slots), device=device),
            xp.asarray(self.owners, device=device),
        )
        return SelectedSlots(*rows) if self.selected else rows

    def graph(self, module: Any, asarray: Callable) -> tuple[NeighborGraph, Array]:
        """Convert selected image coordinates to a graph indexed by local owners."""
        nf, nloc, _ = self.slots.shape
        coord = asarray(self.positions.reshape(nf, self.types.shape[1], 3)[:, :nloc])
        atype = asarray(self.types[:, :nloc])
        graph, types, _ = build_batch_graph(
            module, coord, atype, None, neighbor_list=self
        )
        return graph, types


def graph_system(
    periodic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    import torch

    coord = torch.tensor(
        [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.1, 0.0], [1.8, 1.8, 0.0]],
        dtype=torch.float64,
    )
    box = torch.eye(3, dtype=torch.float64) * 3.0 if periodic else None
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    return coord, atype, box
