# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-resident O(N) neighbor-list strategy backed by ``vesin_torch``.

This provides a :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList`
strategy that replaces the historical all-pairs ghost expansion (~27*N images +
a dense ``[N, 27N]`` distance matrix) with a cell list.  ``vesin_torch`` returns
an ``(i, j, S)`` edge list (local neighbor index ``j`` plus integer periodic
image ``S``); we materialize only the *real-neighbor* ghosts ``coord[j] + S@box``
and hand back the standard extended quartet ``(extended_coord, extended_atype,
nlist, mapping)``, so the rest of the model is unchanged.

The neighbor search runs on the device of the input coordinates (CPU or CUDA),
so on a GPU the whole build stays on the GPU.  When the inputs are numpy arrays
(the array-API ``dpmodel`` backend) the build is bridged through a CPU torch
tensor and the result converted back to numpy.  The search itself is
non-differentiable -- it runs on detached coordinates -- while the returned
``extended_coord`` is rebuilt from the (possibly grad-carrying) input
coordinates so autograd for forces/virials flows through unchanged.
"""

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.graph.selection import (
    rank_candidate_rows,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    EdgeNeighborList,
    NeighborList,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import PairExcludeMask
from deepmd.pt_expt.neighbor.edge_list import (
    edge_schema_from_ij_shifts,
    image_offsets,
    merge_frame_edge_schemas,
    real_atom_edge_mask,
)
from deepmd.pt_expt.neighbor.vesin_search import (
    VesinNeighborSearch,
)


def is_vesin_torch_available() -> bool:
    """Whether the device-capable ``vesin_torch`` neighbor list is importable."""
    try:
        from vesin_torch import NeighborList  # noqa: F401
    except (ImportError, OSError, RuntimeError):
        return False
    return True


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
        return_mode: str = "extended",
        pair_excl: "PairExcludeMask | None" = None,
    ) -> tuple[Any, Any, Any, Any] | EdgeNeighborList:
        """Build the extended system + candidate neighbor list with vesin.

        See :meth:`deepmd.dpmodel.neighbor.neighbor_list.NeighborList.build`.  The
        returned ``nlist`` is distance-sorted and truncated to ``sum(sel)``
        (matching the default builder); the lower interface still re-formats /
        type-splits it.

        Parameters
        ----------
        pair_excl : PairExcludeMask or None, optional
            When provided, excluded type pairs are erased from the returned
            neighbor list (entries set to ``-1``) by
            :func:`~deepmd.dpmodel.neighbor.nlist.apply_pair_exclusion_nlist`.
            This is the OWNING application site (decision #18/A4): the exported
            lower (``forward_common_atomic``) no longer re-applies model-level
            ``pair_exclude_types`` -- it is applied once here at nlist BUILD
            time. ``return_mode='edges'`` does not support ``pair_excl``; a
            :class:`NotImplementedError` is raised in that combination.
        """
        if return_mode == "edges" and pair_excl is not None:
            raise NotImplementedError(
                "pair_excl is not supported with return_mode='edges'; "
                "use apply_pair_exclusion (graph variant) on the returned EdgeNeighborList."
            )
        is_numpy = not isinstance(coord, torch.Tensor)
        # vesin runs on the device of the inputs: numpy (the dpmodel backend) is
        # bridged through CPU torch; torch tensors stay on their own device.  Pin
        # the ambient default device (cf. the ``with torch.device(...)`` guard
        # around ``nl.compute`` below) so ``as_tensor`` is not affected by a
        # placeholder default device -- e.g. tests set a CUDA default, under
        # which a device-less ``as_tensor`` triggers CUDA init even for CPU input.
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

        if return_mode == "edges":
            frame_edges = [
                _build_single_edges(
                    coord_t[ff],
                    box_t[ff] if box_t is not None else None,
                    atype_t[ff],
                    rcut,
                    self._search,
                    ff,
                )
                for ff in range(nframes)
            ]
            schema = merge_frame_edge_schemas(frame_edges)
            if is_numpy:
                return EdgeNeighborList(
                    coord=schema.coord.detach().cpu().numpy(),
                    atype=schema.atype.cpu().numpy(),
                    edge_index=schema.edge_index.cpu().numpy(),
                    edge_vec=schema.edge_vec.detach().cpu().numpy(),
                    edge_scatter_index=schema.edge_scatter_index.cpu().numpy(),
                    edge_mask=schema.edge_mask.cpu().numpy(),
                )
            return schema
        if return_mode != "extended":
            raise ValueError(f"Unsupported neighbor-list return_mode: {return_mode!r}")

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


def _build_single_edges(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    atype: torch.Tensor,
    rcut: float,
    search: VesinNeighborSearch,
    frame: int,
) -> EdgeNeighborList:
    """Single-frame ``vesin`` output converted directly to edge vectors."""
    device = positions.device
    nloc = positions.shape[0]
    if nloc == 0:
        return edge_schema_from_ij_shifts(
            positions,
            atype,
            cell,
            torch.zeros(0, dtype=torch.int64, device=device),
            torch.zeros(0, dtype=torch.int64, device=device),
            torch.zeros(0, 3, dtype=positions.dtype, device=device),
            rcut,
        )

    ii, jj, ss = search.compute(positions, cell, rcut, frame=frame)
    # ss is int64 from the helper; edge_schema_from_ij_shifts accepts int shifts.
    return edge_schema_from_ij_shifts(
        positions=positions,
        atype=atype,
        cell=cell,
        ii=ii,
        jj=jj,
        shifts=ss,
        rcut=rcut,
    )
