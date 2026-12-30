# SPDX-License-Identifier: LGPL-3.0-or-later
"""Default neighbor-list builder with dense and cell-list search paths."""

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_hint_dynamic_size,
    xp_index_iota,
    xp_scatter_sum,
    xp_take_along_axis,
    xp_take_rows,
)

from .graph import (
    search,
)
from .graph.selection import (
    neighbor_order,
)
from .neighbor_list import (
    NeighborList,
)
from .nlist import (
    _pad_rows,
    build_neighbor_list,
    extend_coordinates,
)

# Bound row padding to four times the compact edge count; more skewed candidate
# distributions keep the compact representation to avoid excessive memory use.
_PADDED_CANDIDATE_OVERHEAD_LIMIT = 4


def _select_nearest_padded(
    center: Array,
    neighbor_ext: Array,
    distance: Array,
    ncenters: int,
    nsel: int,
) -> Array | None:
    """Select neighbors by sorting independent, padded center rows.

    The non-decreasing center IDs from cell_candidates give a unique rank
    within each row. Stable row sorts then order by distance and extended
    index. The widest row determines the allocation, so the row width must
    be concrete. Return None if padding would use excessive storage.
    """
    xp = array_api_compat.array_namespace(center, neighbor_ext, distance)
    device = array_api_compat.device(center)
    ones = xp.ones_like(center)
    count_per_center = xp_scatter_sum(
        xp.zeros((ncenters,), dtype=xp.int64, device=device), 0, center, ones
    )
    max_candidates = int(xp.max(count_per_center))
    if max_candidates == 0:
        return xp.full((ncenters, nsel), -1, dtype=xp.int64, device=device)

    edge_count = center.shape[0]
    padded_size = ncenters * max_candidates
    if padded_size > _PADDED_CANDIDATE_OVERHEAD_LIMIT * max(edge_count, 1):
        return None

    center_start = xp.cumulative_sum(count_per_center) - count_per_center
    edge_iota = xp_index_iota(center)
    rank = edge_iota - xp.take(center_start, center, axis=0)
    slot = center * max_candidates + rank

    neighbor_rows = xp_scatter_sum(
        xp.zeros((padded_size,), dtype=xp.int64, device=device),
        0,
        slot,
        neighbor_ext + 1,
    )
    neighbor_rows = xp.reshape(neighbor_rows - 1, (ncenters, max_candidates))
    distance_rows = xp_scatter_sum(
        xp.zeros((padded_size,), dtype=distance.dtype, device=device),
        0,
        slot,
        distance,
    )
    distance_rows = xp.reshape(distance_rows, (ncenters, max_candidates))
    distance_rows = xp.where(
        neighbor_rows >= 0,
        distance_rows,
        xp.full_like(distance_rows, float("inf")),
    )

    # Stable sorting the secondary key first preserves the dense builder's
    # extended-index tie break for equal distances.
    order = xp.argsort(neighbor_rows, axis=1, stable=True)
    neighbor_rows = xp_take_along_axis(neighbor_rows, order, axis=1)
    distance_rows = xp_take_along_axis(distance_rows, order, axis=1)
    order = xp.argsort(distance_rows, axis=1, stable=True)
    neighbor_rows = xp_take_along_axis(neighbor_rows, order, axis=1)

    return _pad_rows(neighbor_rows[:, : min(nsel, max_candidates)], nsel)


def _supports_padded_selection(coord: Array) -> bool:
    """Whether row padding can use eager, data-dependent Python dimensions."""
    if array_api_compat.is_numpy_array(coord):
        return True
    if array_api_compat.is_torch_array(coord):
        import torch

        # Padding reads the row width on the host, so tracing uses the compact sort.
        device = array_api_compat.device(coord)
        return device.type in ("cpu", "cuda") and not torch.compiler.is_compiling()
    return False


def _build_neighbor_list_cell(
    coord: Array,
    atype: Array,
    nloc: int,
    rcut: float,
    nsel: int,
) -> Array:
    """Select by center, distance and extended index.

    NumPy and eager PyTorch on CPU/CUDA use bounded row-wise sorts when
    padding is economical. Tracing uses a compact global sort to avoid a
    host-dependent shape.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    device = array_api_compat.device(coord)
    nframes = atype.shape[0]
    if nloc == 0:
        return xp.full((nframes, 0, nsel), -1, dtype=xp.int64, device=device)

    center, neighbor_ext, distance = search.cell_candidates(coord, atype, nloc, rcut)
    ncenters = nframes * nloc
    if _supports_padded_selection(coord):
        nlist = _select_nearest_padded(center, neighbor_ext, distance, ncenters, nsel)
        if nlist is not None:
            return xp.reshape(nlist, (nframes, nloc, nsel))

    center, neighbor_ext, distance = search.order_by_image(
        center, neighbor_ext, distance
    )
    order, rank = neighbor_order(center, distance, ncenters)
    selected = xp.nonzero(rank < nsel)[0]
    if not isinstance(selected.shape[0], int):
        xp_hint_dynamic_size(selected)
    edges = xp_take_rows(order, selected)
    selected_center = xp_take_rows(center, edges)
    selected_rank = xp_take_rows(rank, selected)
    selected_neighbor = xp_take_rows(neighbor_ext, edges)

    # Each (center, rank) slot is unique, so scatter-add into a zero array and
    # store ``neighbor + 1``; subtracting one afterwards creates -1 padding.
    slot = selected_center * nsel + selected_rank
    nlist = xp_scatter_sum(
        xp.zeros((ncenters * nsel,), dtype=xp.int64, device=device),
        0,
        slot,
        selected_neighbor + 1,
    )
    return xp.reshape(nlist - 1, (nframes, nloc, nsel))


class DefaultNeighborList(NeighborList):
    """Adaptive builder using dense search for small systems and spatial cells
    for larger systems.

    Both paths first replicate the cell into periodic images with
    :func:`~deepmd.dpmodel.neighbor.nlist.extend_coord_with_ghosts`.  Small systems
    use an all-pairs distance matrix for its lower constant
    overhead.  Larger supported arrays use a Cartesian cell list whose candidate
    count is linear at constant density.
    """

    def _build(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        rcut: float,
        sel: list[int],
    ) -> tuple[Array, Array, Array, Array]:
        """Select mixed rows for NeighborList.build by dense or cell search.

        Subsequent exclusions leave vacancies without backfilling.
        """
        nloc = atype.shape[1]
        extended_coord, extended_atype, mapping, _ = extend_coordinates(
            coord, atype, box, rcut
        )
        # Type quotas apply to the selected mixed row. The spatial path avoids
        # the nloc*nall distance matrix for larger supported arrays.
        if search.supports_cell_list(coord, nloc, periodic=box is not None):
            nlist = _build_neighbor_list_cell(
                extended_coord,
                extended_atype,
                nloc,
                rcut,
                sum(sel),
            )
        else:
            nlist = build_neighbor_list(
                extended_coord,
                extended_atype,
                nloc,
                rcut,
                sel,
                distinguish_types=False,
            )
        return extended_coord, extended_atype, nlist, mapping
