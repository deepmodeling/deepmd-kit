# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph geometry for the CUDA charge and dipole training operators."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
    PME_MESH,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )


def training_geometry(
    topologies: dict[str, Topology],
    kernel: int,
    order: int,
) -> tuple[tuple[torch.Tensor, ...], list[int]]:
    """Bind the supplied discrete grid and all differentiable geometry operands."""
    pairs = topologies[ALL_PAIRS]
    geometry = [pairs.index.long(), pairs.vec.double(), pairs.mask.bool()]
    grid = 0
    dims = (0, 0, 0)
    if K_GRID in topologies:
        k = topologies[K_GRID]
        geometry.extend(
            (
                k.coord.double(),
                k.volume.double(),
                k.vec.double(),
                k.mask.bool(),
                k.slot.long(),
            )
        )
        grid = 1
    elif PME_MESH in topologies:
        mesh = topologies[PME_MESH]
        geometry.extend(
            (
                mesh.coord.double(),
                mesh.volume.double(),
                mesh.box.double(),
                mesh.mask.bool(),
            )
        )
        grid = 2
        dims = (mesh.mode_1.numel(), mesh.mode_2.numel(), mesh.mode_3.numel())
    return tuple(geometry), [kernel, grid, order, *dims]
