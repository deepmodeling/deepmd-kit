# SPDX-License-Identifier: LGPL-3.0-or-later
"""Complete intra-frame pair topology for interactions without a cutoff.

A module whose interaction acts between every two atoms of a system, such as
a non-periodic long-range module, cannot read its geometry from the
short-range :class:`~deepmd.dpmodel.neighbor.local.graph.NeighborGraph`. It
declares the :data:`ALL_PAIRS` topology instead: every unordered pair of valid
nodes sharing a frame, listed once with ``src < dst``. The pairs are generated
from the per-frame node counts alone, so their storage is the true pair count
``sum_f n_f (n_f - 1) / 2`` with neither a distance search nor padding to the
widest frame. Pairs of types excluded by the model-level pair exclusion are
left out, as they are left out of the neighbor graph. Masked guard pairs
keep the pair count dynamic even for a batch of isolated atoms. An empty
node axis has no valid guard endpoint.

A partitioned open frame uses :class:`DomainPairs` to visit all sources
for each owned target. Its positions remain differentiable through both
sides of each pair, including the transfer of remote sources.

An autograd backend makes the explicit pair displacements
:attr:`PairGraph.vec` a leaf next to the short-range ``edge_vec``.
The gradient is pulled back
to the nodes by :func:`~deepmd.execution.response.edges.pair_force_virial`.
"""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    ClassVar,
)

import array_api_compat

from deepmd.dpmodel.neighbor.local.graph import (
    count_frame_nodes,
    pad_and_guard_edges,
)
from deepmd.tensors.array_api import (
    xp_index_iota,
)
from deepmd.tensors.segments import (
    expand_ranges,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.evaluation.computation import (
        FrameExchange,
    )
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.tensors.array_api import (
        Array,
    )

ALL_PAIRS = "all_pairs"
"""Name of the topology holding every unordered pair of valid nodes of a frame."""


@dataclass(frozen=True, slots=True)
class DomainPairs:
    """The physical node coordinates and source exchange of one open frame."""

    positions: Array
    exchange: FrameExchange
    pair_excl: PairExclusions | None


@dataclass
class PairGraph:
    """Unordered pairs of nodes on the flat node axis of a NeighborGraph."""

    index: Array
    """(2, P) int64  [src, dst] with src < dst; both endpoints in one frame."""
    vec: Array
    """(P, 3) float  r_src - r_dst; the geometry leaf of the pair interaction."""
    mask: Array
    """(P,) bool  real (1) vs guard (0) pairs; guards join node 0 to itself."""

    PERIODIC: ClassVar[bool] = False
    GEOMETRY: ClassVar[tuple[str, ...]] = ("vec",)
    """Fields in the precision of the geometry."""
    LEAVES: ClassVar[tuple[str, ...]] = ("vec",)
    """Fields an autograd backend makes leaves of the energy."""
    AXES: ClassVar[dict[str, dict[int, str]]] = {
        "index": {1: "entry"},
        "vec": {0: "entry"},
        "mask": {0: "entry"},
    }
    """Dynamic axes of every field: the pair axis."""


def unordered_pair_index(n_node: Array, node_mask: Array | None = None) -> Array:
    """Enumerate the unordered pairs of valid nodes within every frame.

    Within a frame of ``n`` valid nodes the pairs follow the row-major order
    of the strict upper triangle, ``(0, 1), (0, 2), ..., (0, n-1), (1, 2), ...``.
    In the compact sequence of valid nodes, each source contributes one
    contiguous range from the next node to the end of its own frame.

    The pair count is data dependent, so the enumeration runs eagerly.

    Parameters
    ----------
    n_node
        Per-frame node counts with shape ``(nf,)``.
    node_mask
        Validity of the flat nodes with shape ``(N,)``; ``None`` takes every
        node as valid. Invalid nodes appear in no pair.

    Returns
    -------
    Array
        The ``[src, dst]`` node indices with shape ``(2, P)``, int64.
    """
    xp = array_api_compat.array_namespace(n_node)
    count = xp.astype(n_node, xp.int64, copy=False)
    if node_mask is not None:
        count = count_frame_nodes(count, node_mask)
    stop = xp.repeat(xp.cumulative_sum(count), count)
    src, dst = expand_ranges(stop, stop - xp_index_iota(stop) - 1)
    if node_mask is not None:
        position = xp.astype(xp.nonzero(node_mask)[0], xp.int64, copy=False)
        src = xp.take(position, src, axis=0)
        dst = xp.take(position, dst, axis=0)
    return xp.stack([src, dst])


def build_pair_graph(
    coord: Array,
    n_node: Array,
    atype: Array,
    node_mask: Array | None = None,
    pair_excl: PairExclusions | None = None,
) -> PairGraph:
    """Build the :data:`ALL_PAIRS` topology of flat node coordinates.

    Parameters
    ----------
    coord
        Node coordinates with shape ``(N, 3)``, frame-major over ``n_node``.
        A differentiable input keeps :attr:`PairGraph.vec` differentiable.
    n_node
        Per-frame node counts with shape ``(nf,)``.
    atype
        Node types with shape ``(N,)``; invalid nodes carry any type.
    node_mask
        Validity of the nodes with shape ``(N,)``, or ``None`` when every
        node is valid.
    pair_excl
        The model-level pair exclusion, or ``None``; pairs of excluded types
        are left out.

    Returns
    -------
    PairGraph
        The unordered pairs of valid nodes and their displacements, followed
        by two masked guard pairs when the node axis is nonempty.
    """
    xp = array_api_compat.array_namespace(coord)
    index = unordered_pair_index(n_node, node_mask)
    if pair_excl is not None:
        keep = pair_excl.edge_keep_mask(index, atype)
        index = xp.take(index, xp.reshape(xp.nonzero(keep)[0], (-1,)), axis=1)
    src, dst = index[0, ...], index[1, ...]
    vec = xp.take(coord, src, axis=0) - xp.take(coord, dst, axis=0)
    return _guarded_pairs(index, vec, coord.shape[0], 2)


# Guard pairs of the pair topology of a batch without non-periodic frames.
_GUARD_PAIRS = 4


def _guarded_pairs(index: Array, vec: Array, nodes: int, guards: int) -> PairGraph:
    """A guard pair requires a valid node zero even when its mask is false."""
    return PairGraph(
        *pad_and_guard_edges(index, vec, None, min_edges=guards if nodes else 0)
    )


def empty_pair_graph(like: Array) -> PairGraph:
    """The pair topology of a batch without non-periodic frames: guard pairs only.

    A nonempty node axis uses :data:`_GUARD_PAIRS`, which differs from the two
    rows of the index and the three components of the vectors: a compiled
    graph would identify a pair axis of the length of one of those axes with
    it, and split at the reductions over the pairs.
    """
    xp = array_api_compat.array_namespace(like)
    device = array_api_compat.device(like)
    index = xp.zeros((2, 0), dtype=xp.int64, device=device)
    vec = xp.zeros((0, 3), dtype=like.dtype, device=device)
    return _guarded_pairs(index, vec, like.shape[0], _GUARD_PAIRS)


def check_complete_frames(box: Array | None) -> None:
    """Reject a cell, since the all-pairs topology covers non-periodic frames.

    Parameters
    ----------
    box
        Simulation cells, or ``None`` for non-periodic systems.

    Raises
    ------
    NotImplementedError
        If a cell is given.
    """
    if box is not None:
        raise NotImplementedError(
            "This long-range model requires non-periodic input. For a "
            "non-periodic system, omit the cell (box=None). For a periodic "
            "system, use a model configured with periodic: true."
        )
