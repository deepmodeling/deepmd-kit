# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame layouts for molecular sequences and Cartesian query points."""

from dataclasses import (
    replace,
)

import array_api_compat

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    compact_nodes,
)
from deepmd.tensors.array_api import (
    Array,
    xp_check_all,
    xp_take_rows,
    xp_type_indices,
)


def prepare_grid(
    coord: Array, atype: Array, grid: Array, query_type: int
) -> tuple[Array, Array]:
    """Append query centers after the source atoms in each frame.

    Only the original atom columns supply neighbors. Appending the grid
    leaves source indices unchanged for every query chunk.
    """
    nf, na = atype.shape
    if (
        grid.ndim not in (2, 3)
        or grid.shape[0] != nf
        or (grid.ndim == 3 and grid.shape[2] != 3)
        or (grid.ndim == 2 and grid.shape[1] % 3)
    ):
        raise ValueError(
            f"Expected grid with shape ({nf}, ngrid, 3) or ({nf}, 3 * ngrid), "
            f"got {grid.shape}."
        )
    if grid.shape[1] == 0:
        raise ValueError("grid must contain at least one point per frame")
    xp = array_api_compat.array_namespace(coord, atype, grid)
    grid = xp.reshape(xp.astype(grid, coord.dtype, copy=False), (nf, -1, 3))
    xp_check_all(xp.isfinite(grid), "Expected finite grid coordinates")
    xp_check_all(atype < query_type, "The grid type is reserved for queries")
    types = xp.full(
        grid.shape[:2],
        query_type,
        dtype=atype.dtype,
        device=array_api_compat.device(atype),
    )
    return (
        xp.concat((xp.reshape(coord, (nf, na, 3)), grid), axis=1),
        xp.concat((atype, types), axis=1),
    )


def pack_molecules(
    coord: Array,
    atype: Array,
    box: Array | None,
    n_node: Array | None = None,
    *,
    min_frame_size: int,
    max_frame_size: int | None = None,
) -> tuple[NeighborGraph, Array, Array | None]:
    """Pack complete nonperiodic frames and retain their original token columns.

    Rectangular coordinates and types include padding with negative types.
    Flat input supplies the number of real atoms per frame in ``n_node``.
    Returns the molecular graph, the flat types and the indices into the
    original rectangular input, or None for already packed frames.
    """
    xp = array_api_compat.array_namespace(coord, atype)
    device = array_api_compat.device(atype)
    if box is not None and xp.any(box != 0):
        raise ValueError("A molecular descriptor cannot evaluate periodic frames.")
    atype = xp_type_indices(atype)
    index = None
    if n_node is None:
        if atype.ndim != 2 or coord.shape not in (
            (*atype.shape, 3),
            (atype.shape[0], 3 * atype.shape[1]),
        ):
            raise ValueError("Rectangular molecular coordinates and types must match.")
        positions = xp.reshape(coord, (-1, 3))
        types = xp.reshape(atype, (-1,))
        width = atype.shape[1]
        mask = atype >= 0
        n_node = xp.sum(xp.astype(mask, xp.int64), axis=1)
        index = xp.nonzero(xp.reshape(mask, (-1,)))[0]
        if index.shape[0] != types.shape[0]:
            positions = xp_take_rows(positions, index)
            types = xp_take_rows(types, index)
    else:
        if (
            n_node.ndim != 1
            or not xp.isdtype(n_node.dtype, "integral")
            or atype.ndim != 1
            or coord.shape != (atype.shape[0], 3)
            or (xp.sum(n_node) != atype.shape[0]) | xp.any(atype < 0)
        ):
            raise ValueError(
                "Packed molecular frames require n_node counts matching real atoms."
            )
        n_node = xp.astype(n_node, xp.int64, copy=False)
        positions, types = coord, atype
        width = int(xp.max(n_node)) if n_node.shape[0] else 0
    if xp.any(n_node < min_frame_size):
        raise ValueError(
            f"A molecular frame needs at least {min_frame_size} real atoms."
        )
    if max_frame_size is not None and xp.any(n_node > max_frame_size):
        raise ValueError(
            f"A molecular frame needs at most {max_frame_size} real atoms."
        )
    if index is None:
        mask = xp.arange(width, dtype=xp.int64, device=device) < n_node[:, None]
    # Start and end tokens surround the original frame columns.
    marker = xp.ones((mask.shape[0], 1), dtype=xp.bool, device=device)
    graph = NeighborGraph(
        n_node=n_node,
        coord=positions,
        token_mask=xp.concat((marker, mask, marker), axis=1),
        edge_index=xp.empty((2, 0), dtype=xp.int64, device=device),
        edge_vec=positions[:0, :],
        edge_mask=xp.empty((0,), dtype=xp.bool, device=device),
    )
    return graph, types, index


def bind_molecular_edges(
    molecule: NeighborGraph, graph: NeighborGraph, atype: Array
) -> NeighborGraph:
    """Align local edges with the packed coordinates of complete molecules."""
    xp = array_api_compat.array_namespace(atype)
    flat = xp.reshape(atype, (-1,))
    assert molecule.coord is not None
    if molecule.coord.shape[0] != flat.shape[0]:
        graph, _ = compact_nodes(graph, flat >= 0)
    return replace(graph, coord=molecule.coord, token_mask=molecule.token_mask)
