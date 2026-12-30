# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded neighbor rows from Vesin cell lists.

Vesin returns local pairs and integer image shifts on CPU or NVIDIA CUDA.
Only shifted periodic images require extra coordinates. The detached
search supplies indices while differentiable coordinates and cells supply
the image positions used for forces and virials.
"""

from functools import (
    lru_cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.graph.selection import (
    rank_candidate_rows,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.execution.neighbor.edge_list import (
    image_offsets,
    real_atom_edge_mask,
)
from deepmd.execution.neighbor.vesin_search import (
    VesinNeighborSearch,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
    resolve_device,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


@lru_cache
def _vesin_ready(device: torch.device) -> bool:
    """Check the installed Torch binding and the live target once per device."""
    try:
        resolve_device(device)
        from vesin_torch import NeighborList  # noqa: F401
    except (ImportError, OSError, RuntimeError, ValueError):
        return False
    return True


def is_vesin_torch_available(device: torch.device | str = "cpu") -> bool:
    """Return whether the Vesin binding can run on the requested device."""
    target = device if isinstance(device, torch.device) else torch.device(device)
    return (target.type == "cpu" or is_nvidia(target)) and _vesin_ready(target)


def require_vesin_available(device: torch.device) -> None:
    """Check a forced search before allocating candidate storage."""
    if is_vesin_torch_available(device):
        return
    if device.type != "cpu" and not is_nvidia(device):
        raise ValueError(
            f"Vesin requires CPU or NVIDIA CUDA tensors, got {device} "
            "without NVIDIA CUDA support in PyTorch."
        )
    resolve_device(device)
    raise ImportError(
        f"Vesin neighbor search on {device} requires vesin[torch]>=0.6 "
        "compatible with the installed PyTorch."
    )


class VesinNeighborList(NeighborList):
    """O(N) neighbor-list strategy using the ``vesin_torch`` cell list.

    Implements the :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList`
    interface.  Works on torch tensors (on their own device) and on numpy arrays
    (bridged through a CPU torch tensor); the returned quartet matches the
    namespace and device of the input coordinates.
    """

    def __init__(
        self, skin: float = 0.0, *, search: VesinNeighborSearch | None = None
    ) -> None:
        self._search = search or VesinNeighborSearch(skin=skin)

    def build(
        self,
        coord: Any,
        atype: Any,
        box: Any,
        rcut: float,
        sel: list[int],
        *,
        pair_excl: "PairExcludeMask | None" = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Return distance-ranked image rows, leaving excluded slots vacant."""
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
        coord_t = coord_t.reshape(nframes, nloc, 3)
        if box_t is not None:
            box_t = box_t.reshape(nframes, 3, 3)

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
                    [ec, torch.zeros((pad, 3), dtype=ec.dtype, device=device)], dim=0
                )
                ea = torch.cat(
                    [ea, torch.full((pad,), -1, dtype=ea.dtype, device=device)], dim=0
                )
                mp = torch.cat(
                    [mp, torch.zeros((pad,), dtype=mp.dtype, device=device)], dim=0
                )
            ext_coords.append(ec)
            ext_atypes.append(ea)
            nlists.append(nl)
            mappings.append(mp)
        extended_coord = torch.stack(ext_coords, dim=0)
        extended_atype = torch.stack(ext_atypes, dim=0)
        nlist = torch.stack(nlists, dim=0)
        mapping = torch.stack(mappings, dim=0)

        if pair_excl is not None:
            from deepmd.dpmodel.neighbor.nlist import (
                apply_pair_exclusion_nlist,
            )

            nlist = apply_pair_exclusion_nlist(nlist, extended_atype, pair_excl)

        if is_numpy:
            return (
                extended_coord.detach().cpu().numpy(),
                extended_atype.cpu().numpy(),
                nlist.cpu().numpy(),
                mapping.cpu().numpy(),
            )
        return extended_coord, extended_atype, nlist, mapping

    def candidates(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor | None,
        atype: torch.Tensor,
        rcut: float,
        frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return centers, owners, shifted edge IDs and their image coordinates."""
        # Vesin requires a non-null array of points.
        if not positions.shape[0]:
            empty = positions.new_empty((0,), dtype=torch.int64)
            return empty, empty, empty, positions
        ii, jj, ss = self._search.compute(positions, cell, rcut, frame=frame)
        # Phantom endpoints cannot contribute to the candidate width. That
        # width participates in the backend's ordering of equidistant images.
        (real,) = torch.where(real_atom_edge_mask(atype, jj, ii))
        ii, jj = ii[real], jj[real]
        if cell is None:
            return ii, jj, jj[:0], positions[:0]
        ss = ss[real]
        (shifted,) = torch.where(torch.any(ss != 0, dim=1))
        images = positions[jj[shifted]] + image_offsets(ss[shifted], cell)
        return ii, jj, shifted, images


@torch.no_grad()
def select_vesin_rows(
    positions: torch.Tensor,
    dst: torch.Tensor,
    source: torch.Tensor,
    rcut: float,
    limit: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return selected Vesin edge IDs and their slots in center order."""
    # Vesin may interleave rows. The stable grouping preserves the search
    # order within each row, including each distinct image of a single owner.
    counts = torch.bincount(dst, minlength=positions.shape[0])
    group = torch.argsort(dst, stable=True)
    distance = torch.linalg.vector_norm(source - positions[dst], dim=-1)
    distance = torch.where(distance <= rcut, distance, torch.inf)
    ids, slot = rank_candidate_rows(distance[group], counts, limit, rcut)
    return group[ids], slot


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

    ii, jj, shifted, out_coords = strategy.candidates(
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

    ids, slot = select_vesin_rows(
        positions, ii, extended_coord.detach()[neigh_idx], rcut, nsel
    )
    nlist = torch.full((nloc, nsel), -1, dtype=torch.int64, device=device)
    nlist[ii[ids], slot] = neigh_idx[ids]
    return extended_coord, extended_atype, nlist, mapping
