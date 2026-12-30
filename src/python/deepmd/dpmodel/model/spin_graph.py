# SPDX-License-Identifier: LGPL-3.0-or-later
"""Rank explicit physical neighbors for a virtual-spin model."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.spin import (
    build_site_graph,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )

    from .spin_model import (
        SpinModelBase,
    )


def build_spin_graph(
    model: SpinModelBase,
    coord: Array,
    atype: Array,
    spin: Array,
    n_node: Array,
    n_local: Array | None,
    edge_index: Array,
    edge_mask: Array,
    *,
    mapping: Array | None = None,
) -> tuple[NeighborGraph, Array]:
    """Expand a physical candidate graph into ranked pairs of displaced sites.

    Each unmasked edge names one physical image, excluding only the center's
    own image. The input must cover the cutoff plus twice the maximum spin
    displacement. Coordinates, types and spins include explicit ghosts,
    with physical counts per frame. The owner and its virtual partner
    share the same periodic translation.

    For a periodic system whose images all have local owners, ``mapping``
    maps extended physical rows to the flat owned atom axis. A partition
    with remote ghosts keeps those rows and omits the mapping.
    """
    xp = array_api_compat.array_namespace(coord)
    src, dst = edge_index
    valid = edge_mask & (src != dst)
    src, dst = src[valid], dst[valid]
    precision = model.atomic_model.ranked_edge_precision()
    return build_site_graph(
        coord,
        atype,
        model.virtual_displacement(spin, atype, model.virtual_scale_mask),
        model.ntypes_real,
        n_node,
        n_local,
        rcut=model.get_rcut(),
        limit=model.atomic_model.get_nsel(),
        pair_excl=model.atomic_model.pair_excl,
        coord_dtype=get_xp_precision(xp, "global"),
        edge_dtype=get_xp_precision(xp, precision) if precision is not None else None,
        candidates=ImageEdges(coord, dst, src, coord[src]),
        mapping=mapping,
    )
