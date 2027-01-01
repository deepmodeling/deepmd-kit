# SPDX-License-Identifier: LGPL-3.0-or-later
"""Toolkit-Ops (``nvalchemiops``) neighbor-list strategy.

A :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList` implementation that
builds the extended representation ``(extended_coord, extended_atype, nlist,
mapping)`` or ranked image edges using the device-resident neighbor-list kernels
in ``nvalchemiops``.

Toolkit-Ops returns a dense ``[total_atoms, max_neighbors]`` neighbor matrix over
the flattened batch of real atoms. Candidates follow the canonical bounded image
order (distance, lattice shell, lexicographic shift, owner). The search uses
detached coordinates. Reconstructing images from differentiable positions
and cells preserves force and virial gradients.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.execution.neighbor.edge_list import (
    ImageCandidates,
    image_search_radius,
)
from deepmd.execution.neighbor.nvalchemi.search import (
    matrix_candidates,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.neighbor.graph.builder import (
        ImageEdges,
    )


class NvNeighborList(NeighborList):
    """Build bounded neighborhoods with Toolkit-Ops on the coordinate device.

    Periodic frames share each shifted ghost among all centers that use it.
    Non-periodic frames contain only local atoms.
    """

    def _build(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        sel: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return canonically ranked candidate rows with width ``sum(sel)``."""
        limit = sum(sel)
        return _nv_candidates(coord, atype, box, rcut, limit).extended(
            atype, rcut, limit
        )

    def ranked_edges(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        limit: int,
    ) -> ImageEdges:
        """Select real Toolkit-Ops images in canonical distance-shift-owner order."""
        return _nv_candidates(coords, atype, box, rcut, limit).ranked_edges(rcut, limit)


def _nv_candidates(
    coords: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    limit: int,
) -> ImageCandidates:
    """Search real atoms with Toolkit-Ops and lift endpoints to the batch axis.

    Excluding phantom sites (``atype < 0``) before the search prevents padded
    frames from inflating matrix width or introducing masked holes into
    unsaturated candidate rows.
    """
    nf, nloc = atype.shape[:2]
    coords = coords.reshape(nf, nloc, 3)
    cell = None if box is None else box.reshape(nf, 3, 3).to(coords)
    if cell is not None and nf and nloc:
        coords = normalize_coord(coords, cell)
    radius = image_search_radius(rcut, coords.dtype, cell)
    return matrix_candidates(coords, atype, cell, radius, limit)
