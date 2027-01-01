# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fixed external neighborhoods and independent atomic energy references."""

from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.atomistic.neighbors import (
    SelectedSlots,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.atomic_model.geometry import (
    build_batch_graph,
)
from deepmd.dpmodel.composition import (
    EnergyModel,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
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


def atomic_energy_reference(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    *,
    fparam: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the atomic equations on explicit slots and sum by frame."""
    atomic = model.atomic_model
    positions, types, mapping, slots = extend_input_and_build_neighbor_list(
        coord,
        atype,
        model.get_rcut(),
        model.get_sel(),
        mixed_types=model.mixed_types(),
        box=box,
        pair_excl=atomic.pair_excl,
    )
    result = atomic.forward_common_atomic(
        positions, types, slots, mapping=mapping, fparam=fparam
    )
    return {**result, "energy_redu": result["energy"].sum(dim=1)}
