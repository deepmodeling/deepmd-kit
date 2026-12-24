# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-ragged CUDA neighbor-graph builder for ``pt_expt`` (``method='nv'``).

Operates directly on flat ragged ``(N, 3)`` batches for all graph-lower models
(DPA1, DPA2, Repformers, DPA4, DPA4.5, DPA4C, LES/SOG, etc.), avoiding the
rectangular widen -> unpad -> nonzero -> compact_nodes round-trip:

- A single fused preparation pass computes ``batch_ptr``, ``batch_idx``,
  phantom-atom detection, per-frame FP64 reciprocal cells and shift bounds,
  exact in-cell periodic coordinate wrapping, and (for small/medium frames)
  warp-per-atom neighbor counts + exclusive scan into one 56-byte D2H summary.
- Small and medium frames complete via a lock-free warp-ballot CSR fill kernel
  with zero dense ``(N, max_neighbors)`` allocations, zero capacity retries,
  and zero Warp launch overhead.
- Large frames and extreme-aspect periodic cells delegate the geometric search
  to ``nvalchemiops`` directly on the flat wrapped coordinates with an adaptive
  capacity cache, then unpack via a fused warp-per-atom decode kernel.

The CUDA kernels are compiled AOT into ``libdeepmd_op_pt.so``
(``source/op/pt/ragged_nv_graph.cu``). When the CUDA kernels are absent (for
example, in a CPU-only build), execution falls back transparently to the
standard rectangular PyTorch builder.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
    apply_pair_exclusion,
    attach_edge_csr,
)
from deepmd.pt.utils.nv_nlist import (
    NV_CELL_LIST_THRESHOLD,
    NV_NONPERIODIC_CELL_LIST_THRESHOLD,
    _input_device_context,
    choose_nv_nlist_method,
    is_nv_available,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.utils.exclude_mask import (
        PairExcludeMask,
    )

__all__ = [
    "build_ragged_neighbor_graph_nv",
    "search_verlet_pairs",
]

_INT32_MAX = (1 << 31) - 1

# Adaptive nvalchemiops starting capacity cache keyed by (round(rcut, 4), periodic).
_CAPACITY_CACHE: dict[tuple[float, bool], int] = {}
_CAPACITY_CACHE_MAX_ENTRIES = 64


def _cuda_ops_available() -> bool:
    """Return whether the AOT ``deepmd::ragged_nv_*`` CUDA kernels are loaded."""
    try:
        from deepmd.pt.cxx_op import (
            has_op,
        )
    except (ImportError, OSError, RuntimeError):
        return False
    return has_op("ragged_nv_prep_and_count", "cuda")


def _fallback_padded(
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExcludeMask | None,
    *,
    with_csr: bool,
) -> NeighborGraph:
    """Delegate to the standard padded ragged builder for fallback cases."""
    from deepmd.pt_expt.utils.graph_builder import (
        _build_ragged_neighbor_graph_padded,
    )

    return _build_ragged_neighbor_graph_padded(
        "nv",
        coord,
        atype,
        n_node,
        box,
        rcut,
        pair_excl,
        with_csr=with_csr,
    )


def _grow_search_capacity(capacity: int) -> int:
    """Grow nvalchemiops capacity by 1.25x, rounded up (mirrors nv_graph_builder)."""
    return (capacity * 5 + 3) // 4


def _build_source_csr(
    src: torch.Tensor,
    edge_mask: torch.Tensor,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(source_order, source_row_ptr)`` matching ``build_edge_csr``."""
    device = src.device
    if n_nodes < _INT32_MAX:
        key_dtype = torch.int32
        src_key_in = src.to(torch.int32)
    else:
        key_dtype = torch.int64
        src_key_in = src
    pad = torch.full((), n_nodes, dtype=key_dtype, device=device)
    source_key = torch.where(edge_mask, src_key_in, pad)
    sorted_source, source_order = torch.sort(source_key, stable=True)
    boundaries = torch.arange(n_nodes + 1, dtype=key_dtype, device=device)
    source_row_ptr = torch.searchsorted(sorted_source, boundaries, right=False)
    return source_order, source_row_ptr


def _reconstruct_differentiable_edge_vec(
    coord_flat: torch.Tensor,
    cell: torch.Tensor | None,
    batch_idx: torch.Tensor,
    wrap_shift: torch.Tensor | None,
    edge_index: torch.Tensor,
    shift: torch.Tensor | None,
    edge_frame: torch.Tensor | None,
    e_valid: int,
) -> torch.Tensor:
    """Recompute ``edge_vec`` differentiably with respect to ``coord`` and ``box``."""
    if cell is not None:
        assert wrap_shift is not None
        # Wrap subtraction uses FP64 so large integer wrap counts (|w| > 2^24)
        # do not lose precision in FP32 while preserving exact gradients wrt
        # both coord_flat and cell.
        batch_idx_i64 = batch_idx.to(torch.int64)
        coord_d = coord_flat.to(torch.float64)
        cell_d = cell.to(torch.float64)
        cell_per_atom_d = cell_d.index_select(0, batch_idx_i64)
        coord_norm_grad = (
            coord_d - (wrap_shift.unsqueeze(1) @ cell_per_atom_d).squeeze(1)
        ).to(dtype=coord_flat.dtype)
    else:
        coord_norm_grad = coord_flat

    src_valid = edge_index[0, :e_valid]
    dst_valid = edge_index[1, :e_valid]
    ev_valid = coord_norm_grad.index_select(
        0, src_valid
    ) - coord_norm_grad.index_select(0, dst_valid)
    if cell is not None:
        assert shift is not None and edge_frame is not None
        cell_e = cell.index_select(0, edge_frame)
        shift_f = shift.to(dtype=cell.dtype)
        ev_valid = ev_valid + (shift_f.unsqueeze(1) @ cell_e).squeeze(1)

    guard = coord_flat.new_zeros((2, 3))
    return torch.cat([ev_valid, guard], dim=0)


def _search_and_decode_nv_matrix(
    coord_norm: torch.Tensor,
    cell_detached: torch.Tensor | None,
    batch_idx: torch.Tensor,
    batch_ptr: torch.Tensor,
    shift_range: torch.Tensor | None,
    num_half_shifts: torch.Tensor | None,
    widest: int,
    max_half_sh: int,
    nf: int,
    rcut: float,
    need_grad: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    int,
]:
    """Run ``nvalchemiops`` directly on flat ragged atoms and unpack via fused CUDA."""
    from nvalchemiops.neighbors.neighbor_utils import (
        estimate_max_neighbors,
    )
    from nvalchemiops.torch.neighbors import (
        neighbor_list,
    )

    device = coord_norm.device
    periodic = cell_detached is not None
    cap_key = (round(float(rcut), 4), periodic)
    cached_cap = _CAPACITY_CACHE.get(cap_key)
    if cached_cap is None:
        start_cap = max(
            64,
            int(estimate_max_neighbors(float(rcut), atomic_density=0.25)),
        )
    else:
        start_cap = cached_cap

    nv_method = choose_nv_nlist_method(widest, periodic=periodic, device=device)
    extra_nl_kwargs: dict[str, Any] = {}
    if nv_method == "batch_naive":
        extra_nl_kwargs["max_atoms_per_system"] = int(widest)
        if (
            periodic
            and shift_range is not None
            and num_half_shifts is not None
            and max_half_sh <= _INT32_MAX
        ):
            extra_nl_kwargs["shift_range_per_dimension"] = shift_range
            extra_nl_kwargs["num_shifts_per_system"] = num_half_shifts
            extra_nl_kwargs["max_shifts_per_system"] = int(max_half_sh)

    pbc = torch.ones((nf, 3), dtype=torch.bool, device=device) if periodic else None

    search_cap = start_cap
    with _input_device_context(device):
        while True:
            nlist_result = neighbor_list(
                coord_norm,
                float(rcut),
                cell=cell_detached,
                pbc=pbc,
                batch_idx=batch_idx,
                batch_ptr=batch_ptr,
                method=nv_method,
                max_neighbors=int(search_cap),
                return_neighbor_list=False,
                wrap_positions=False,
                **extra_nl_kwargs,
            )
            # The cell-list backend also allocates a shift matrix without
            # periodic boundaries. Only a periodic cell gives it meaning.
            neighbor_matrix, num_neighbors = nlist_result[:2]
            shifts_mat = nlist_result[2] if periodic else None

            row_ptr, max_found, e_valid = torch.ops.deepmd.ragged_nv_scan_num_neighbors(
                num_neighbors
            )
            if max_found <= search_cap:
                if cached_cap is None or search_cap > cached_cap:
                    if len(_CAPACITY_CACHE) >= _CAPACITY_CACHE_MAX_ENTRIES:
                        _CAPACITY_CACHE.clear()
                    _CAPACITY_CACHE[cap_key] = int(search_cap)
                break
            search_cap = max(int(max_found), _grow_search_capacity(search_cap))

    edge_index, edge_vec, edge_mask, shift, edge_frame = (
        torch.ops.deepmd.ragged_nv_decode_matrix(
            neighbor_matrix,
            num_neighbors,
            shifts_mat,
            row_ptr,
            coord_norm,
            cell_detached,
            batch_idx,
            int(e_valid),
            need_grad,
        )
    )
    return (
        edge_index,
        None if need_grad else edge_vec,
        edge_mask,
        shift if (need_grad and periodic) else None,
        edge_frame if (need_grad and periodic) else None,
        row_ptr,
        int(e_valid),
    )


class _SearchResult(NamedTuple):
    """Destination-major ragged edges and optional periodic image data."""

    edge_index: torch.Tensor
    edge_vec: torch.Tensor | None
    mask: torch.Tensor
    rows: torch.Tensor
    count: int
    batch: torch.Tensor
    winding: torch.Tensor | None
    shift: torch.Tensor | None
    frame: torch.Tensor | None


def _search_pairs(
    coord_flat: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    cell_detached: torch.Tensor | None,
    rcut: float,
    with_images: bool,
    *,
    allow_matrix: bool = True,
) -> _SearchResult | None:
    """Run the native search or decode a Toolkit-Ops matrix when requested."""
    periodic = cell_detached is not None
    (
        meta_t,
        batch_idx,
        batch_ptr,
        coord_norm,
        wrap_shift_raw,
        shift_range_raw,
        num_half_shifts_raw,
        cell_bound_raw,
        row_ptr,
    ) = torch.ops.deepmd.ragged_nv_prep_and_count(
        coord_flat.detach(),
        atype.reshape(-1),
        n_node,
        cell_detached,
        rcut,
        with_images,
        NV_CELL_LIST_THRESHOLD if periodic else NV_NONPERIODIC_CELL_LIST_THRESHOLD,
    )

    wrap_shift = wrap_shift_raw if (periodic and with_images) else None
    shift_range = shift_range_raw if periodic else None
    num_half_shifts = num_half_shifts_raw if periodic else None
    cell_bound = cell_bound_raw if periodic else None

    widest, has_phantom, _, search, bad_flag, max_half_sh, e_valid = meta_t.tolist()
    if has_phantom != 0 or bad_flag != 0:
        return None

    if search:
        edge_index, edge_vec_raw, edge_mask, shift_raw, edge_frame_raw = (
            torch.ops.deepmd.ragged_nv_fill_native(
                coord_norm,
                batch_idx,
                batch_ptr,
                cell_detached,
                shift_range,
                cell_bound,
                row_ptr,
                rcut,
                int(e_valid),
                with_images,
                search == 2,  # The naive search squares the cutoff in FP64.
            )
        )
        edge_vec = None if with_images else edge_vec_raw
        shift = shift_raw if (with_images and periodic) else None
        edge_frame = edge_frame_raw if (with_images and periodic) else None
    elif not allow_matrix:
        return None
    else:
        (
            edge_index,
            edge_vec,
            edge_mask,
            shift,
            edge_frame,
            row_ptr,
            e_valid,
        ) = _search_and_decode_nv_matrix(
            coord_norm,
            cell_detached,
            batch_idx,
            batch_ptr,
            shift_range,
            num_half_shifts,
            int(widest),
            int(max_half_sh),
            len(n_node),
            rcut,
            with_images,
        )

    return _SearchResult(
        edge_index,
        edge_vec,
        edge_mask,
        row_ptr,
        int(e_valid),
        batch_idx,
        wrap_shift,
        shift,
        edge_frame,
    )


def search_verlet_pairs(
    positions: torch.Tensor,
    count: torch.Tensor,
    cell: torch.Tensor | None,
    radius: float,
    *,
    allow_matrix: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Express single-frame candidate images relative to unwrapped coordinates."""
    result = _search_pairs(
        positions,
        count.new_zeros(len(positions)),
        count,
        None if cell is None else cell.unsqueeze(0),
        radius,
        True,
        allow_matrix=allow_matrix,
    )
    if result is None:
        return None
    src, dst = result.edge_index[:, : result.count]
    if cell is None:
        images = src.new_zeros((result.count, 3))
    else:
        assert result.winding is not None and result.shift is not None
        winding = result.winding.long()
        images = result.shift.long() + winding[dst] - winding[src]
    return dst, src, images, result.rows


def build_ragged_neighbor_graph_nv(
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExcludeMask | None,
    *,
    with_csr: bool = False,
) -> NeighborGraph:
    """Build a carry-all :class:`NeighborGraph` directly on flat ragged CUDA batches.

    Matches the rectangular padded ``method='nv'`` builder mathematically and
    autograd-wise while avoiding rectangular padding, dense neighbor-matrix
    masking, and unnecessary device-to-host synchronizations.

    Parameters
    ----------
    coord : torch.Tensor
        Flat local atomic coordinates with shape ``(N, 3)``, frame-major over
        ``n_node``, dtype ``float32`` or ``float64``.
    atype : torch.Tensor
        Flat local atom types with shape ``(N,)``.
    n_node : torch.Tensor
        Atoms per frame with shape ``(nf,)``.
    box : torch.Tensor or None
        Simulation cell with shape ``(nf, 3, 3)`` or ``(nf, 9)``, or ``None``
        for non-periodic systems.
    rcut : float
        Cutoff radius in coordinate units.
    pair_excl : PairExcludeMask or None
        Optional model-level pair exclusion folded into ``edge_mask``.
    with_csr : bool, default: False
        Whether to attach destination/source CSR views.

    Returns
    -------
    NeighborGraph
        Carry-all neighbor graph on the flat node axis with ``min_edges=2``
        trailing guard edges.
    """
    if not coord.is_cuda or not is_nv_available(coord.device):
        return _fallback_padded(
            coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )

    nf = int(n_node.shape[0])
    coord_flat = coord.reshape(-1, 3)
    n_atoms = int(coord_flat.shape[0])
    rcut_f = float(rcut)

    if nf == 0 or n_atoms == 0:
        device = coord_flat.device
        n_node_i64 = n_node if n_node.dtype == torch.int64 else n_node.to(torch.int64)
        edge_index = torch.zeros((2, 2), dtype=torch.int64, device=device)
        edge_vec_empty = coord_flat.new_zeros((2, 3))
        if torch.is_grad_enabled():
            if coord_flat.requires_grad:
                edge_vec_empty = edge_vec_empty + coord_flat.sum() * 0.0
            if box is not None and box.requires_grad:
                edge_vec_empty = (
                    edge_vec_empty + box.to(dtype=coord_flat.dtype).sum() * 0.0
                )
        edge_mask = torch.zeros((2,), dtype=torch.bool, device=device)
        if with_csr:
            row_ptr_empty = torch.zeros(
                (n_atoms + 1,), dtype=torch.int64, device=device
            )
            order_empty = torch.arange(2, dtype=torch.int64, device=device)
            return NeighborGraph(
                n_node=n_node_i64,
                edge_index=edge_index,
                edge_vec=edge_vec_empty,
                edge_mask=edge_mask,
                destination_order=order_empty,
                destination_row_ptr=row_ptr_empty,
                source_order=order_empty,
                source_row_ptr=row_ptr_empty,
                destination_sorted=True,
            )
        return NeighborGraph(
            n_node=n_node_i64,
            edge_index=edge_index,
            edge_vec=edge_vec_empty,
            edge_mask=edge_mask,
        )

    if (
        rcut_f <= 0.0
        or coord_flat.dtype not in (torch.float32, torch.float64)
        or atype.dtype not in (torch.int32, torch.int64)
        or n_node.dtype not in (torch.int32, torch.int64)
        or atype.device != coord_flat.device
        or n_node.device != coord_flat.device
        or (box is not None and box.device != coord_flat.device)
        or not _cuda_ops_available()
    ):
        return _fallback_padded(
            coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )

    device = coord_flat.device
    periodic = box is not None
    cell = (
        box.reshape(nf, 3, 3).to(device=device, dtype=coord_flat.dtype)
        if periodic
        else None
    )
    cell_detached = cell.detach().contiguous() if cell is not None else None
    need_grad = bool(
        torch.is_grad_enabled()
        and (coord_flat.requires_grad or (cell is not None and cell.requires_grad))
    )

    pairs = _search_pairs(coord_flat, atype, n_node, cell_detached, rcut_f, need_grad)
    if pairs is None:
        return _fallback_padded(
            coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )
    edge_index, edge_mask, row_ptr = pairs.edge_index, pairs.mask, pairs.rows
    e_valid = pairs.count
    if need_grad:
        edge_vec_out = _reconstruct_differentiable_edge_vec(
            coord_flat,
            cell,
            pairs.batch,
            pairs.winding,
            edge_index,
            pairs.shift,
            pairs.frame,
            e_valid,
        )
    else:
        assert pairs.edge_vec is not None
        edge_vec_out = pairs.edge_vec

    n_node_i64 = n_node if n_node.dtype == torch.int64 else n_node.to(torch.int64)
    has_pair_excl = pair_excl is not None and len(pair_excl.get_exclude_types()) > 0

    if not has_pair_excl and with_csr:
        e_total = int(e_valid) + 2
        destination_order = torch.arange(e_total, dtype=torch.int64, device=device)
        source_order, source_row_ptr = _build_source_csr(
            edge_index[0], edge_mask, n_atoms
        )
        return NeighborGraph(
            n_node=n_node_i64,
            edge_index=edge_index,
            edge_vec=edge_vec_out,
            edge_mask=edge_mask,
            destination_order=destination_order,
            destination_row_ptr=row_ptr,
            source_order=source_order,
            source_row_ptr=source_row_ptr,
            destination_sorted=True,
        )

    graph = NeighborGraph(
        n_node=n_node_i64,
        edge_index=edge_index,
        edge_vec=edge_vec_out,
        edge_mask=edge_mask,
    )
    if has_pair_excl:
        graph = apply_pair_exclusion(
            graph, atype.reshape(n_atoms), pair_excl, compact=False
        )
    if with_csr:
        graph = attach_edge_csr(
            graph,
            n_atoms,
            canonicalize=False,
            destination_sorted=False,
        )
    return graph
