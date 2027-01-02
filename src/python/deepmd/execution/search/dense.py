# SPDX-License-Identifier: LGPL-3.0-or-later
"""Default neighbor-list builder with dense and cell-list search paths."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from deepmd.atomistic.neighbors import (
    NeighborList,
)
from deepmd.dpmodel.neighbor.local import bins as search
from deepmd.dpmodel.neighbor.local.dense import (
    dense_graph,
    dense_pair_geometry,
    extend_coordinates,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    apply_pair_exclusion_nlist,
)
from deepmd.dpmodel.neighbor.local.selection import (
    _pad_rows,
    neighbor_order,
    nlist_distinguish_types,
)
from deepmd.execution.geometry.csr import (
    finalize_neighbor_graph,
)
from deepmd.tensors.array_api import (
    Array,
    xp_add_at,
    xp_hint_dynamic_size,
    xp_index_iota,
    xp_take_along_axis,
    xp_take_rows,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        GraphLayout,
        NeighborGraph,
    )


def candidate_radius(rcut: float, *, eps: float, extent: float = 0.0) -> float:
    """Cover an inclusive cutoff with a strict floating-point search.

    The provider and the ranking step can add the image translation to
    different endpoints. Allow rounding in the translation, subtraction
    and three-component norm. Selection still tests the original radius.
    """
    return float(rcut + 8 * eps * (rcut + extent))


def extend_input_and_build_neighbor_list(
    coord: Array,
    atype: Array,
    rcut: float,
    sel: list[int],
    mixed_types: bool = False,
    box: Array | None = None,
    pair_excl: PairExclusions | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Return extended positions, types, owners and selected image rows."""
    extended_coord, extended_atype, mapping, _ = extend_coordinates(
        coord, atype, box, rcut
    )
    nlist = build_neighbor_list(
        extended_coord,
        extended_atype,
        atype.shape[1],
        rcut,
        sel,
        distinguish_types=(not mixed_types),
        pair_excl=pair_excl,
    )
    return extended_coord, extended_atype, mapping, nlist


def build_neighbor_list(
    coord: Array,
    atype: Array,
    nloc: int,
    rcut: float,
    sel: int | list[int],
    distinguish_types: bool = True,
    pair_excl: PairExclusions | None = None,
) -> Array:
    """Select nearest image indices in stable distance order.

    Parameters
    ----------
    coord, atype
        Extended positions with shape (nf, nall, 3) or (nf, 3 * nall)
        and types with shape (nf, nall). Negative types mark padding.
    nloc
        Number of local centers at the start of each frame.
    rcut
        Inclusive cutoff in Å.
    sel
        Total mixed limit or per-type limits.
    distinguish_types
        Apply type quotas after taking the nearest sum(sel) candidates.
    pair_excl
        Excluded pairs leave empty slots without backfilling.

    Returns
    -------
    Array
        Selected image indices with shape (nf, nloc, sum(sel)).
        Empty slots contain -1.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    nf, nall = atype.shape
    coord = xp.reshape(coord, (nf, nall, 3))
    if isinstance(sel, int):
        sel = [sel]
    limit = sum(sel)
    _, distance, keep = dense_pair_geometry(
        coord, atype, coord[:, :nloc, :], atype[:, :nloc], rcut
    )
    keys = xp.where(keep, distance, xp.inf)
    order = xp.argsort(keys, axis=-1, stable=True)[..., : min(limit, nall)]
    nlist = xp.where(xp_take_along_axis(keep, order, axis=2), order, -1)
    nlist = _pad_rows(xp.astype(nlist, xp.int64, copy=False), limit)
    if distinguish_types:
        nlist = nlist_distinguish_types(nlist, atype, sel)
    return apply_pair_exclusion_nlist(nlist, atype, pair_excl)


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
    count_per_center = xp_add_at(
        xp.zeros((ncenters,), dtype=xp.int64, device=device), center, ones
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

    neighbor_rows = xp_add_at(
        xp.zeros((padded_size,), dtype=xp.int64, device=device),
        slot,
        neighbor_ext + 1,
    )
    neighbor_rows = xp.reshape(neighbor_rows - 1, (ncenters, max_candidates))
    distance_rows = xp_add_at(
        xp.zeros((padded_size,), dtype=distance.dtype, device=device),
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
        device = coord.device
        return device.type in ("cpu", "cuda") and not torch.compiler.is_compiling()
    return False


def _binned_rows(
    pairs: tuple[Array, Array, Array],
    nframes: int,
    nloc: int,
    nsel: int,
) -> Array:
    """Select by center, distance and extended index.

    NumPy and eager PyTorch on CPU/CUDA use bounded row-wise sorts when
    padding is economical. Tracing uses a compact global sort to avoid a
    host-dependent shape.
    """
    center, neighbor_ext, distance = pairs
    xp = array_api_compat.array_namespace(center)
    device = center.device
    ncenters = nframes * nloc
    if _supports_padded_selection(distance):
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
    nlist = xp_add_at(
        xp.zeros((ncenters * nsel,), dtype=xp.int64, device=device),
        slot,
        selected_neighbor + 1,
    )
    return xp.reshape(nlist - 1, (nframes, nloc, nsel))


class DefaultNeighborList(NeighborList):
    """Adaptive builder using dense search for small systems and spatial cells
    for larger systems.

    Both paths first replicate the cell into periodic images with
    :func:`~deepmd.dpmodel.neighbor.local.dense.extend_coord_with_ghosts`.  Small systems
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
        pairs = search.binned_pairs(
            extended_coord, extended_atype, nloc, rcut, periodic=box is not None
        )
        if pairs is not None:
            nlist = _binned_rows(pairs, atype.shape[0], nloc, sum(sel))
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


def build_neighbor_graph(
    coord: Array,
    atype: Array,
    box: Array | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExclusions | None = None,
    compact: bool = False,
    n_sources: int | None = None,
) -> NeighborGraph:
    """Build every directed image pair inside the cutoff by an all-pairs search.

    Each edge retains its image displacement and points to the local owner.
    The geometric selection is independent of descriptor quotas.

    Parameters
    ----------
    coord
        (nf, nloc, 3) or (nf, nloc*3) local coordinates.
    atype
        (nf, nloc) local atom types; ``type < 0`` marks a virtual atom (excluded
        as both a center and a neighbor).
    box
        (nf, 3, 3) or (nf, 9) simulation cell; ``None`` for non-periodic.
    rcut
        Inclusive cutoff radius. Only the center's own extended index is
        excluded, so distinct atoms may have zero separation.
    layout
        Edge-axis length policy before pair exclusions. The default appends
        masked guards when the graph has at least one node.
    with_csr
        Whether to construct destination/source CSR views for a consumer that
        requires edge-grouped reductions.
    canonicalize
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.
    pair_excl
        Optional :class:`~deepmd.dpmodel.neighbor.local.exclusions.PairExclusions`
        for model-level ``pair_exclude_types``. When given,
        :func:`apply_pair_exclusion` is applied after the geometric search. ``None``
        (default) leaves all geometrically valid edges present.
    compact
        Passed to :func:`apply_pair_exclusion`; see that function for details.
        Ignored when ``pair_excl`` is ``None``.
    n_sources
        Number of leading atom columns in each frame. Trailing query points
        act only as centers. By default every column is an atom.
    """
    nf, nloc = atype.shape
    graph = dense_graph(coord, atype, box, rcut, layout, n_sources=n_sources)
    return finalize_neighbor_graph(
        graph,
        nf * nloc,
        atype=atype,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
        presorted=True,
    )
