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
    Any,
)

import torch

from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.execution.neighbor.edge_list import (
    image_offsets,
    rank_image_rows,
    real_atom_edge_mask,
    select_image_edges,
)
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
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

        nframes = atype_t.shape[0]
        nloc = atype_t.shape[1]
        nsel = sum(sel)
        coord_t = coord_t.reshape(nframes, nloc, 3)
        if box_t is not None:
            box_t = box_t.reshape(nframes, 3, 3)
            if nframes and nloc:
                coord_t = normalize_coord(coord_t, box_t)

        if not nframes:
            extended_coord = coord_t
            extended_atype = atype_t
            nlist = torch.empty((0, nloc, nsel), dtype=torch.int64, device=device)
            mapping = torch.empty((0, nloc), dtype=torch.int64, device=device)
        else:
            frame_results = [
                _build_single(
                    coord_t[ff],
                    box_t[ff] if box_t is not None else None,
                    atype_t[ff],
                    rcut,
                    sel,
                    self,
                    ff,
                )
                for ff in range(nframes)
            ]
            max_nall = max(ec.shape[0] for ec, _, _, _ in frame_results)
            device = coord_t.device
            ext_coords, ext_atypes, nlists, mappings = [], [], [], []
            for ec, ea, nl, mp in frame_results:
                pad = max_nall - ec.shape[0]
                if pad > 0:
                    ec = torch.cat(
                        [ec, torch.zeros((pad, 3), dtype=ec.dtype, device=device)],
                        dim=0,
                    )
                    ea = torch.cat(
                        [ea, torch.full((pad,), -1, dtype=ea.dtype, device=device)],
                        dim=0,
                    )
                    mp = torch.cat(
                        [mp, torch.zeros((pad,), dtype=mp.dtype, device=device)],
                        dim=0,
                    )
                ext_coords.append(ec)
                ext_atypes.append(ea)
                nlists.append(nl)
                mappings.append(mp)
            extended_coord = torch.stack(ext_coords, dim=0)
            extended_atype = torch.stack(ext_atypes, dim=0)
            nlist = torch.stack(nlists, dim=0)
            mapping = torch.stack(mappings, dim=0)

        if is_numpy:
            return (
                extended_coord.detach().cpu().numpy(),
                extended_atype.cpu().numpy(),
                nlist.cpu().numpy(),
                mapping.cpu().numpy(),
            )
        return extended_coord, extended_atype, nlist, mapping

    def ranked_edges(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        sel: list[int],
        *,
        mixed_types: bool = True,
        require_order: bool = True,
    ) -> ImageEdges:
        """Select real Vesin images in canonical distance-shift-owner order."""
        limit = sum(sel)
        nf, nloc = atype.shape
        coords = coords.reshape(nf, nloc, 3)
        if box is not None:
            box = box.to(coords).reshape(nf, 3, 3)
            if nf and nloc:
                coords = normalize_coord(coords, box)
        if not atype.numel() or not limit:
            empty = atype.new_empty(0, dtype=torch.int64)
            centers = coords.reshape(-1, 3)
            return ImageEdges(centers, empty, empty, centers[:0])

        frames = []
        for frame in range(nf):
            pos = coords[frame]
            cell = None if box is None else box[frame]
            dst, src, shifts, shifted, images = self.candidates(
                pos, cell, atype[frame], rcut, frame
            )
            source = pos[src]
            source[shifted] = images
            edges = select_image_edges(
                ImageEdges(pos, dst, src, source),
                shifts,
                torch.bincount(dst, minlength=nloc),
                rcut,
                sel,
                destination_sorted=self._search.sorted,
                mixed_types=mixed_types,
                require_order=require_order,
            )
            offset = frame * nloc
            frames.append((edges.dst + offset, edges.src + offset, edges.images))
        dst, src, source = (
            parts[0] if nf == 1 else torch.cat(parts)
            for parts in zip(*frames, strict=True)
        )
        return ImageEdges(coords.reshape(-1, 3), dst, src, source)

    def candidates(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor | None,
        atype: torch.Tensor,
        rcut: float,
        frame: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return centers, owners, lattice shifts, shifted edge IDs and images."""
        # Vesin requires a non-null array of points.
        if not positions.shape[0]:
            empty = positions.new_empty((0,), dtype=torch.int64)
            return empty, empty, None, empty, positions
        ii, jj, ss = self._search.compute(positions, cell, rcut, frame=frame)
        (real,) = torch.where(real_atom_edge_mask(atype, jj, ii))
        ii, jj = ii[real], jj[real]
        if cell is None:
            return ii, jj, None, jj[:0], positions[:0]
        ss = ss[real]
        (shifted,) = torch.where(torch.any(ss != 0, dim=1))
        images = positions[jj[shifted]] + image_offsets(ss[shifted], cell)
        return ii, jj, ss, shifted, images


def _build_single(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    atype: torch.Tensor,
    rcut: float,
    sel: list[int],
    strategy: VesinNeighborList,
    frame: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-frame ``(i,j,S)`` -> minimal-extended conversion.

    The cell list runs on detached coordinates (the search is
    non-differentiable); the returned ``extended_coord`` is rebuilt from
    ``positions`` so gradients flow to the local atoms and box.
    """
    device = positions.device
    nsel = sum(sel)
    nloc = positions.shape[0]

    ii, jj, ss, shifted, out_coords = strategy.candidates(
        positions, cell, atype, rcut, frame
    )
    out_idx = jj[shifted]
    nghost = int(out_idx.shape[0])

    extended_coord = torch.cat([positions, out_coords], dim=0)
    extended_atype = torch.cat([atype, atype[out_idx]], dim=0)
    mapping = torch.cat(
        [torch.arange(nloc, dtype=torch.int64, device=device), out_idx], dim=0
    )

    # remap neighbor column indices: ghosts -> [nloc, nloc + nghost)
    neigh_idx = jj.clone()
    neigh_idx[shifted] = torch.arange(
        nloc, nloc + nghost, dtype=torch.int64, device=device
    )

    ids, slot = rank_image_rows(
        ImageEdges(positions, ii, jj, extended_coord.detach()[neigh_idx]),
        ss,
        torch.bincount(ii, minlength=nloc),
        rcut,
        nsel,
        destination_sorted=strategy._search.sorted,
    )
    nlist = torch.full((nloc, nsel), -1, dtype=torch.int64, device=device)
    nlist[ii[ids], slot] = neigh_idx[ids]
    return extended_coord, extended_atype, nlist, mapping
