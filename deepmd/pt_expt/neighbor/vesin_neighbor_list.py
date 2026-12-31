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

    def _candidate_edges(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor | None,
        atype: torch.Tensor,
        rcut: float,
        frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return centers, owners, shifted edge IDs, and their integer shifts."""
        # Vesin requires a non-null array of points.
        if not positions.shape[0]:
            empty = positions.new_empty((0,), dtype=torch.int64)
            return empty, empty, empty, empty.new_empty((0, 3))
        ii, jj, ss = self._search.compute(positions, cell, rcut, frame=frame)
        # Phantom endpoints cannot contribute to the candidate width. That
        # width participates in the backend's ordering of equidistant images.
        (real,) = torch.where(real_atom_edge_mask(atype, jj, ii))
        ii, jj = ii[real], jj[real]
        if cell is None:
            return ii, jj, jj[:0], ss[:0]
        ss = ss[real]
        (shifted,) = torch.where(torch.any(ss != 0, dim=1))
        return ii, jj, shifted, ss[shifted]

    def candidates(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor | None,
        atype: torch.Tensor,
        rcut: float,
        frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return centers, owners, shifted edge IDs and their image coordinates."""
        if not positions.shape[0]:
            empty = positions.new_empty((0,), dtype=torch.int64)
            return empty, empty, empty, positions
        ii, jj, shifted, ghost_s = self._candidate_edges(
            positions, cell, atype, rcut, frame
        )
        if cell is None:
            return ii, jj, shifted, positions[:0]
        images = positions[jj[shifted]] + image_offsets(ghost_s, cell)
        return ii, jj, shifted, images


# Minimum number of periodic ghost edges required before paying the fixed
# overhead of deduplication (bit-packing + torch.unique + index remap).
# Because downstream neighbor-list grouping is O(nloc * nnei) rather than
# O(nloc * nall), direct per-edge ghost materialization is faster below these
# device-specific crossover points:
#   - CPU: packed 1D sort overhead (~0.05-0.13 ms) breaks even around ~2,400
#     ghosts and wins consistently above 4,096 across single- and
#     multi-threaded runs.
#   - CUDA / accelerators: torch.unique's radix sort and output-size host sync
#     dominate full model evaluations through ~435k ghosts (~24k condensed
#     atoms on high-bandwidth GPUs) and turn net faster past ~500k-635k ghosts
#     (~35k-41k atoms), so keep the direct path below 524,288 ghost edges.
_MIN_GHOSTS_FOR_DEDUP_CPU = 4096
_MIN_GHOSTS_FOR_DEDUP_GPU = 524_288


def _deduplicate_ghosts(
    ghost_j: torch.Tensor,
    ghost_s: torch.Tensor,
    nloc: int,
    max_shift: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deduplicate periodic ghost images by unique ``(j, sx, sy, sz)``.

    Returns ``(unique_j, unique_s, inverse_indices)`` where ``inverse_indices``
    maps each periodic edge to its unique ghost index in ``[0, n_unique)``.
    Uses 1D bit-packed ``int64`` keys when ``j`` and shifts fit within
    ``33 + 3 * 10 = 63`` non-sign bits so ``torch.unique`` runs a 1D radix/int
    sort rather than lexicographic 2D row sorting (which is 4-7x slower on CPU).

    Callers that already synchronize another device scalar can pass a
    pre-fetched ``max_shift`` to avoid an extra device-to-host synchronization
    on CUDA.
    """
    if ghost_j.numel() == 0:
        return ghost_j, ghost_s, torch.empty_like(ghost_j)

    shift_bias = 512
    shift_mask = 0x3FF
    if nloc < (1 << 33):
        if max_shift is None:
            max_shift = int(ghost_s.abs().max())
        if max_shift < shift_bias:
            keys = (
                (ghost_j << 30)
                | ((ghost_s[:, 0] + shift_bias) << 20)
                | ((ghost_s[:, 1] + shift_bias) << 10)
                | (ghost_s[:, 2] + shift_bias)
            )
            uniq_keys, inv = torch.unique(keys, return_inverse=True)
            out_idx = uniq_keys >> 30
            out_shifts = torch.stack(
                [
                    ((uniq_keys >> 20) & shift_mask) - shift_bias,
                    ((uniq_keys >> 10) & shift_mask) - shift_bias,
                    (uniq_keys & shift_mask) - shift_bias,
                ],
                dim=1,
            )
            return out_idx, out_shifts, inv

    ghost_js = torch.cat([ghost_j.unsqueeze(1), ghost_s], dim=1)
    uniq_js, inv = torch.unique(ghost_js, dim=0, return_inverse=True)
    return uniq_js[:, 0], uniq_js[:, 1:], inv


@torch.no_grad()
def select_vesin_rows(
    positions: torch.Tensor,
    dst: torch.Tensor,
    source: torch.Tensor,
    rcut: float,
    limit: int,
    *,
    counts: torch.Tensor | None = None,
    width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return selected Vesin edge IDs and their slots in center order."""
    # Vesin may interleave rows. The stable grouping preserves the search
    # order within each row, including each distinct image of a single owner.
    if counts is None:
        counts = torch.bincount(dst, minlength=positions.shape[0])
    group = torch.argsort(dst, stable=True)
    distance = torch.linalg.vector_norm(source - positions[dst], dim=-1)
    distance = torch.where(distance <= rcut, distance, torch.inf)
    ids, slot = rank_candidate_rows(distance[group], counts, limit, rcut, width=width)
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
    counts: torch.Tensor | None = None
    width: int | None = None

    ii, jj, shifted, ghost_s = strategy._candidate_edges(
        positions, cell, atype, rcut, frame
    )
    if cell is None or nloc == 0:
        out_idx = jj[:0]
        out_coords = positions[:0]
        neigh_idx = jj
    else:
        ghost_j = jj[shifted]
        nghost = int(ghost_j.shape[0])
        min_ghosts = (
            _MIN_GHOSTS_FOR_DEDUP_CPU
            if device.type == "cpu"
            else _MIN_GHOSTS_FOR_DEDUP_GPU
        )
        if nghost == 0 or nghost < min_ghosts:
            out_idx = ghost_j
            out_shifts = ghost_s
            if nghost == 0:
                neigh_idx = jj
            else:
                neigh_idx = jj.clone()
                neigh_idx[shifted] = torch.arange(
                    nloc, nloc + nghost, dtype=torch.int64, device=device
                )
        else:
            # Coalesce the candidate width and max shift into one D2H sync on CUDA.
            counts = torch.bincount(ii, minlength=nloc)
            width, max_shift = torch.stack(
                [counts.max().to(torch.int64), ghost_s.abs().max().to(torch.int64)]
            ).tolist()
            out_idx, out_shifts, inv = _deduplicate_ghosts(
                ghost_j, ghost_s, nloc, max_shift=max_shift
            )
            neigh_idx = jj.clone()
            neigh_idx[shifted] = nloc + inv
        out_coords = positions[out_idx] + image_offsets(out_shifts, cell)

    extended_coord = torch.cat([positions, out_coords], dim=0)
    extended_atype = torch.cat([atype, atype[out_idx]], dim=0)
    mapping = torch.cat(
        [torch.arange(nloc, dtype=torch.int64, device=device), out_idx], dim=0
    )

    ids, slot = select_vesin_rows(
        positions,
        ii,
        extended_coord.detach()[neigh_idx],
        rcut,
        nsel,
        counts=counts,
        width=width,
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
