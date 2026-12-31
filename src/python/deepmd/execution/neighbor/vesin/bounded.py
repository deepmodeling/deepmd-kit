# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded neighbor rows from Vesin cell lists.

Vesin returns local pairs and integer image shifts on CPU or NVIDIA CUDA.
Periodic coordinates are wrapped by whole lattice translations so image shifts
and tie resolution match the dense bounded search. The detached search supplies
indices while differentiable coordinates and cells supply the image positions
used for forces and virials.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.execution.neighbor.edge_list import (
    ImageCandidates,
    bounded_search_radius,
)
from deepmd.execution.neighbor.vesin.graph import (
    vesin_pairs,
)
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.builder import (
        ImageEdges,
    )


class VesinNeighborList(NeighborList):
    """Search on the input tensor's device or on the CPU for NumPy inputs.

    Return extended coordinates, atom types, neighbor indices and the local
    atom mapping in the input array namespace.
    """

    def __init__(
        self, skin: float = 0.0, *, search: VesinNeighborSearch | None = None
    ) -> None:
        self._search = search or VesinNeighborSearch(skin=skin)

    def _build(
        self,
        coord: Any,
        atype: Any,
        box: Any,
        rcut: float,
        sel: list[int],
    ) -> tuple[Any, Any, Any, Any]:
        """Return distance-ranked image rows before pair exclusions."""
        is_numpy = not isinstance(coord, torch.Tensor)
        # Bind the input device during conversion. Otherwise a CUDA default
        # device triggers CUDA initialization even for NumPy inputs.
        device = torch.device("cpu") if is_numpy else coord.device
        with torch.device(device):
            coord_t = torch.as_tensor(coord)
            atype_t = torch.as_tensor(atype).to(torch.int64)
            box_t = None if box is None else torch.as_tensor(box, dtype=coord_t.dtype)

        limit = sum(sel)
        candidates = self._candidates(coord_t, atype_t, box_t, rcut, limit)
        result = candidates.extended(atype_t, rcut, limit)
        return tuple(t.detach().numpy() for t in result) if is_numpy else result

    def ranked_edges(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        limit: int,
    ) -> ImageEdges:
        """Select real Vesin images in canonical distance-shift-owner order."""
        return self._candidates(coords, atype, box, rcut, limit).ranked_edges(
            rcut, limit
        )

    def _candidates(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        limit: int,
    ) -> ImageCandidates:
        """Search wrapped atom positions and preserve the physical source indices."""
        nf, nloc = atype.shape
        coords = coords.reshape(nf, nloc, 3)
        if box is not None:
            box = box.to(coords).reshape(nf, 3, 3)
            if nf and nloc:
                coords = normalize_coord(coords, box)
        if not limit or not atype.numel():
            empty = atype.new_empty(0, dtype=torch.int64)
            return ImageCandidates(coords, box, empty, empty, None, empty, True, 0)

        radius = bounded_search_radius(rcut, coords.dtype, box)
        dst, src, shifts = vesin_pairs(
            coords, box, radius, self._search, atype >= 0, return_vectors=False
        )
        return ImageCandidates(
            coords,
            box,
            dst,
            src,
            shifts if box is not None else None,
            torch.bincount(dst, minlength=nf * nloc),
            destination_sorted=self._search.sorted,
        )
