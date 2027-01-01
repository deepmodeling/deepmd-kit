# SPDX-License-Identifier: LGPL-3.0-or-later
"""Batched NVALCHEMI matrix search and conversion to ordered image edges."""

from __future__ import (
    annotations,
)

import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.atomistic.cell import (
    normalize_coord,
)
from deepmd.atomistic.neighbors import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.local.images import (
    frame_image_bounds,
)
from deepmd.dpmodel.neighbor.local.selection import (
    finalize_neighbor_graph,
)
from deepmd.execution.geometry.candidates import (
    ImageCandidates,
    full_image_graph,
    image_edges,
    image_search_radius,
    search_tensors,
)
from deepmd.execution.search.nvalchemi_availability import (
    input_device_context,
    require_nv_available,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        GraphLayout,
        ImageEdges,
        NeighborGraph,
    )

NV_CELL_LIST_THRESHOLD = 1024
NV_NONPERIODIC_CELL_LIST_THRESHOLD = 4096
# CPU has far less parallelism than CUDA, so the O(N^2) ``batch_naive`` method
# is overtaken by the O(N) ``batch_cell_list`` at a much smaller atom count;
# switch over early regardless of periodicity.
NV_CPU_CELL_LIST_THRESHOLD = 128

# Each search thread retains one measured width, never a matrix or a historical
# maximum. A change in batch layout invalidates the estimate before allocation.
_previous_search = threading.local()


def choose_nv_nlist_method(nloc: int, *, periodic: bool, device: torch.device) -> str:
    """Choose the Toolkit-Ops search for the widest frame in a batch.

    Parameters
    ----------
    nloc
        Maximum number of local atoms in one frame.
    periodic
        Whether the batch is periodic.
    device
        Target device. CPU uses a lower cell-list threshold than CUDA because
        the ``batch_naive`` method does not parallelize well there.

    Returns
    -------
    str
        Toolkit-Ops method name.
    """
    if device.type == "cpu":
        threshold = NV_CPU_CELL_LIST_THRESHOLD
    elif periodic:
        threshold = NV_CELL_LIST_THRESHOLD
    else:
        threshold = NV_NONPERIODIC_CELL_LIST_THRESHOLD
    if nloc >= threshold:
        return "batch_cell_list"
    return "batch_naive"


def initial_nv_capacity(rcut: float) -> int:
    """Estimate the matrix width for an unbounded Toolkit-Ops search."""
    from nvalchemiops.neighbors.neighbor_utils import (
        estimate_max_neighbors,
    )

    return max(64, int(estimate_max_neighbors(float(rcut), atomic_density=0.25)))


def batch_neighbor_matrix(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    batch_idx: torch.Tensor,
    batch_ptr: torch.Tensor,
    widest: int,
    rcut: float,
    capacity: int | None = None,
    *,
    with_rows: bool = False,
    shift_range: torch.Tensor | None = None,
    num_half_shifts: torch.Tensor | None = None,
    max_half_sh: int = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    int,
]:
    """Search flat, wrapped coordinates until all candidate rows fit.

    The native CUDA decoder uses a single scan for row offsets, edge count
    and capacity. The tensor decoder only needs the largest row. Precomputed
    image bounds apply to the naive periodic search when they fit in int32.
    """
    from nvalchemiops.torch.neighbors import (
        neighbor_list,
    )

    device = positions.device
    periodic = cell is not None
    if periodic and shift_range is None:
        # A naive matrix counts one of each pair of opposite shifts plus
        # the origin. Check the product before any narrowing or allocation.
        bounds = frame_image_bounds(cell, rcut)
        total = (2 * bounds.double() + 1).prod(dim=-1)
        half = (total + 1) * 0.5
        max_half_sh = int(half.amax()) if half.numel() else 0
        if max_half_sh > 2**31 - 1:
            raise ValueError("NV periodic image count exceeds the signed int32 range")
        shift_range = bounds.int()
        num_half_shifts = half.int()
    layout = (device, len(positions), len(batch_ptr), widest, periodic, rcut)
    if capacity is None:
        capacity = initial_nv_capacity(rcut)
    if getattr(_previous_search, "layout", None) == layout:
        capacity = max(capacity, _previous_search.width)
    method = choose_nv_nlist_method(widest, periodic=periodic, device=device)
    options: dict[str, Any] = {}
    if method == "batch_naive":
        options["max_atoms_per_system"] = widest
        if (
            periodic
            and shift_range is not None
            and num_half_shifts is not None
            and max_half_sh <= (1 << 31) - 1
        ):
            options["shift_range_per_dimension"] = shift_range
            options["num_shifts_per_system"] = num_half_shifts
            options["max_shifts_per_system"] = max_half_sh

    pbc = (
        torch.ones((len(cell), 3), dtype=torch.bool, device=device)
        if cell is not None
        else None
    )
    rows = None
    edge_count = 0
    with input_device_context(device):
        while True:
            result = neighbor_list(
                positions,
                float(rcut),
                cell=cell,
                pbc=pbc,
                batch_idx=batch_idx,
                batch_ptr=batch_ptr,
                method=method,
                max_neighbors=capacity,
                return_neighbor_list=False,
                wrap_positions=False,
                **options,
            )
            matrix, counts = result[:2]
            if with_rows:
                rows, maximum, edge_count = torch.ops.deepmd.neighbor_matrix_offsets(
                    counts
                )
            else:
                maximum = int(counts.max()) if counts.numel() else 0
            if maximum <= capacity:
                _previous_search.layout = layout
                _previous_search.width = maximum
                # Cell lists can return unused shift storage for nonperiodic
                # systems. Only the periodic search defines image shifts.
                shifts = result[2] if periodic else None
                return matrix, counts, shifts, rows, edge_count
            # Counts include overflow, so the retry needs exactly this width.
            # Release the incomplete matrix and its shifts before reallocating.
            capacity = maximum
            del result, matrix, counts


def nv_search_matrix(
    coord: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    start_capacity: int | None = None,
    node_index: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run the nvalchemiops neighbor search and return the raw matrix output.

    Parameters
    ----------
    coord : (nf, nloc, 3) local coordinates (already reshaped).
    box : (nf, 3, 3) simulation cell, or ``None`` for non-periodic.
    rcut : cutoff radius.
    start_capacity : int or None
        Initial candidate width, estimated from the cutoff if omitted.
        The search grows this width until every neighbor fits.
    node_index : torch.Tensor or None
        Indices of real atoms in the flattened batch, in ascending frame-major
        order. Omit this argument to search every slot. Neighbor indices refer
        to the selected atoms.

    Returns
    -------
    coord : (nf, nloc, 3) coordinates, normalized in-cell if periodic.
    cell : (nf, 3, 3) float box, or ``None`` for non-periodic.
    neighbor_matrix : (total_atoms, capacity) int neighbor matrix, indexed on
        the searched atoms rather than on the batch slots.
    num_neighbors : (total_atoms,) valid neighbor count per center.
    shifts : (total_atoms, capacity, 3) int periodic image shifts.
    """
    device = coord.device
    nf = coord.shape[0]
    cell = None
    if box is not None:
        cell = box.reshape(nf, 3, 3).to(device=device)
        coord = normalize_coord(coord, cell)

    matrix, counts, shifts = _wrapped_matrix(
        *search_tensors(coord, cell), rcut, start_capacity, node_index
    )
    return coord, cell, matrix, counts, shifts


def _wrapped_matrix(
    coord: torch.Tensor,
    cell: torch.Tensor | None,
    rcut: float,
    start_capacity: int | None,
    node_index: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Search wrapped rows without changing the supplied coordinate representatives."""
    require_nv_available(coord.device)
    device = coord.device
    nf, nloc = coord.shape[:2]
    positions = coord.reshape(nf * nloc, 3).detach()
    if node_index is None:
        batch_idx = torch.arange(
            nf, dtype=torch.int32, device=device
        ).repeat_interleave(nloc)
        batch_ptr = torch.arange(nf + 1, dtype=torch.int32, device=device) * nloc
        widest_frame = nloc
    else:
        positions = positions.index_select(0, node_index)
        batch_idx = (node_index // nloc).to(torch.int32)
        counts = torch.bincount(batch_idx.to(torch.int64), minlength=nf)
        batch_ptr = torch.zeros(nf + 1, dtype=torch.int32, device=device)
        batch_ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
        widest_frame = int(counts.max()) if nf > 0 else 0
    matrix, counts, shifts, _, _ = batch_neighbor_matrix(
        positions,
        cell.detach() if cell is not None else None,
        batch_idx,
        batch_ptr,
        widest_frame,
        rcut,
        start_capacity,
    )
    if shifts is None:
        # A nonperiodic search has no image storage. Only active slots are
        # materialized when gathering the edge list.
        shifts = matrix.new_zeros((), dtype=torch.int32).expand(*matrix.shape, 3)
    return matrix, counts, shifts


def neighbor_matrix_edges(
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    shifts: torch.Tensor,
    node_index: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather centers, sources and image shifts in matrix row order.

    The first num_neighbors[i] columns in row i are valid. If the search
    excludes padding, lift both endpoints back onto the flat batch axis.
    """
    width = neighbor_matrix.shape[1]
    cols = torch.arange(width, dtype=torch.long, device=neighbor_matrix.device)
    valid = cols < num_neighbors.unsqueeze(1)
    slots = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()
    dst = slots // width
    src = neighbor_matrix.reshape(-1).index_select(0, slots).to(torch.long)
    shift = shifts.reshape(-1, 3).index_select(0, slots)
    if node_index is not None:
        dst = node_index.index_select(0, dst)
        src = node_index.index_select(0, src)
    return dst, src, shift


def matrix_candidates(
    centers: torch.Tensor,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    radius: float,
    limit: int | None = None,
) -> ImageCandidates:
    """Search real rows of wrapped frames and recover original slot indices."""
    node_index = None
    empty = limit == 0 or not types.numel()
    if not empty and bool((types < 0).any()):
        node_index = torch.nonzero(types.reshape(-1) >= 0).flatten()
        empty = not node_index.numel()
    if empty:
        indices = types.new_empty(0, dtype=torch.int64)
        return ImageCandidates(centers, cell, indices, indices, None, indices, True, 0)

    matrix, counts, shifts = _wrapped_matrix(centers, cell, radius, limit, node_index)
    dst, src, shift = neighbor_matrix_edges(matrix, counts, shifts, node_index)
    return ImageCandidates(
        centers,
        cell,
        dst,
        src,
        shift if cell is not None else None,
        counts.to(torch.int64, copy=False),
        destination_sorted=True,
        width=matrix.shape[1],
    )


def nv_matrix_to_ijs(
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    shifts: torch.Tensor,
    nloc: int,
    node_index: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode nvalchemiops' dense neighbor matrix to a sparse edge list.

    Parameters
    ----------
    neighbor_matrix
        (total_atoms, max_neighbors) int; ``neighbor_matrix[dst, slot] = src``,
        both flattened search indices in ``[0, total_atoms)``. Frames are
        batch-isolated: a neighbor always shares its center's frame.
    num_neighbors
        (total_atoms,) int, valid slot count per center.
    shifts
        (total_atoms, max_neighbors, 3) int periodic image shifts per slot.
    nloc
        Atoms per frame of the rectangular batch the indices are reported on.
    node_index
        (total_atoms,) int, position of each searched atom in that rectangular
        batch. Given when the search ran over a subset of the batch, such as
        its real atoms alone; ``None`` when it ran over every slot, in which
        case the search index and the batch position coincide.

    Returns
    -------
    center_local
        (E,) int64 per-frame local center index ``i``.
    src_local
        (E,) int64 per-frame local neighbor index ``j``.
    shift
        (E, 3) int64 periodic image shift ``S``.
    frame_idx
        (E,) int64 frame of each edge.
    """
    dst, src, shift = neighbor_matrix_edges(
        neighbor_matrix, num_neighbors, shifts, node_index
    )
    shift = shift.to(torch.int64)
    frame_idx = (dst // nloc).to(torch.int64)  # frame of the edge
    center_local = (dst % nloc).to(torch.int64)  # i = center
    src_local = (src % nloc).to(torch.int64)  # j = neighbor
    return center_local, src_local, shift, frame_idx


def build_neighbor_graph_nv(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExclusions | None = None,
    compact: bool = False,
) -> NeighborGraph:
    """Build the full cutoff graph with NVALCHEMI on CPU or NVIDIA CUDA.

    Parameters
    ----------
    coord
        (nf, nloc, 3) or (nf, nloc*3) local coordinates on the search device.
    atype
        (nf, nloc) local atom types. Negative values mark padding.
    box
        (nf, 3, 3) simulation cell, or ``None`` for non-periodic.
    rcut
        cutoff radius.
    layout
        edge-axis length policy; ``None`` => dynamic with ``min_edges`` guards.
    with_csr
        Whether to construct destination/source CSR views for a consumer that
        requires edge-grouped reductions.
    canonicalize
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.
    pair_excl
        Optional :class:`~deepmd.dpmodel.neighbor.local.exclusions.PairExclusions`
        applied after the search. By default all geometrically valid edges
        are retained.
    compact
        With a nonempty exclusion list, remove masked edges from storage
        if True. If False, retain the slots and mark excluded pairs inactive.

    Returns
    -------
    graph
        The local graph with displacements differentiable with respect to
        the coordinates and cell.

    Raises
    ------
    ImportError
        If ``nvalchemi-toolkit-ops`` is not installed.
    """
    device = coord.device
    nf, nloc = atype.shape[:2]
    coord = coord.reshape(nf, nloc, 3)

    # Exclude padded centers and neighbors before the search. Otherwise a
    # single padded frame can widen every row of the candidate matrix.
    atype_flat = torch.as_tensor(atype, device=device).reshape(nf * nloc)
    node_index = torch.nonzero(atype_flat >= 0, as_tuple=False).flatten()
    if node_index.numel():
        # An unpadded batch already has the search layout. Its frame offsets
        # and width are known without a device reduction.
        if node_index.numel() == atype_flat.numel():
            node_index = None
        radius = image_search_radius(rcut, coord.dtype, box)
        coord, cell, matrix, counts, shifts = nv_search_matrix(
            coord, box, radius, node_index=node_index
        )
        dst, src, shift = neighbor_matrix_edges(matrix, counts, shifts, node_index)
    else:
        dst = src = node_index
        shift = node_index.reshape(0, 3)
        cell = None if box is None else box.reshape(nf, 3, 3)
    edges = image_edges(coord, cell, dst, src, shift)
    graph = full_image_graph(
        rcut, atype_flat.reshape(nf, nloc), cell, edges, layout=layout
    )
    return finalize_neighbor_graph(
        graph,
        nf * nloc,
        atype=atype_flat,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize or (with_csr and pair_excl is None),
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
