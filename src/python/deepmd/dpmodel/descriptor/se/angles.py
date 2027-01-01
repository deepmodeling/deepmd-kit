# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact angular environment rows and ordered pairs for SE descriptors."""

from typing import (
    NamedTuple,
)

import array_api_compat
import torch

from deepmd.dpmodel.descriptor.se.moments import (
    moment_input,
)
from deepmd.dpmodel.neighbor.local.edge_pairs import (
    grouped_edge_pairs,
)
from deepmd.dpmodel.neighbor.local.selection import (
    vacant_rows,
)
from deepmd.tensors.array_api import (
    Array,
    xp_has_static_size,
    xp_index_iota,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    segment_sum,
)


class AngularRows(NamedTuple):
    """Center-grouped direction vectors and optional vacant-row multiplicities.

    After filtering or adding vacancies, ``index`` gathers companion
    edge features from the real rows followed by the grouped vacant rows.
    """

    dst: Array
    count: Array
    vector: Array
    multiplicity: Array | None
    index: Array | None
    vacant_owner: Array | None = None


# Unnormalized angular dot products can overflow FP16 before the pair sum.
@torch.autocast("cuda", enabled=False)
@torch.autocast("cpu", enabled=False)
def angular_matrix(left: Array, right: Array) -> Array:
    """Form the rectangular slot-pair dot products without expanding the vector axis."""
    xp = array_api_compat.array_namespace(left, right)
    return xp.matmul(moment_input(left), xp.matrix_transpose(moment_input(right)))[
        ..., None
    ]


def angular_dot(left: Array, right: Array) -> Array:
    """Form a scalar angular input before multiplying by the pair embedding.

    Even a single dot product can exceed the range of half precision.
    The embedding and the unnormalized pair sum use the wider input.
    """
    xp = array_api_compat.array_namespace(left)
    return xp.sum(moment_input(left) * moment_input(right), axis=-1, keepdims=True)


class AngularPairs(NamedTuple):
    """Ordered pairs of angular rows with a common center."""

    q: Array
    k: Array
    dst: Array
    dot: Array
    multiplicity: Array | None

    def reduce(self, embedding: Array, n_nodes: int) -> Array:
        """Sum the dot-product weighted embeddings at each center."""
        values = self.dot * embedding
        xp = array_api_compat.array_namespace(values)
        if self.multiplicity is not None:
            values = values * xp.astype(self.multiplicity[:, None], values.dtype)
        return segment_sum(values, self.dst, n_nodes)


def has_angular_mean(mean: Array) -> bool:
    """Check all species blocks together before constructing vacant angular rows.

    A zero angular mean makes every vacant dot product vanish. A symbolic
    nonzero count retains the general computation under tracing.
    """
    xp = array_api_compat.array_namespace(mean)
    (indices,) = xp.nonzero(xp.reshape(mean[..., 1:], (-1,)))
    size = indices.shape[0]
    return not xp_has_static_size(indices, size) or size != 0


def angular_rows(
    dst: Array,
    count: Array,
    env: Array,
    vacant: Array | None,
    atype: Array,
    *,
    slot: Array | None = None,
    keep: Array | None = None,
) -> AngularRows:
    """Combine selected edges with contributing vacant angular rows.

    Real rows in ``env`` with shape (E, 4) are grouped by ``dst``, with
    ``count`` rows per center. They occupy a prefix unless ``slot`` gives
    explicit positions. Excluded rows where ``keep`` is false occupy slots
    but contribute no pairs. The vacant table has shape (ntypes, width, 4)
    and can be omitted when the angular means vanish.

    Equal consecutive vacant vectors have identical pair embeddings. A
    zero vacant vector contributes nothing because the dot product also
    multiplies the embedding. Real rows retain their geometry derivatives
    even where their normalized vectors evaluate to zero.
    """
    xp = array_api_compat.array_namespace(env)
    dst = xp.astype(dst, xp.int64, copy=False)
    extra = None
    if vacant is not None and vacant.shape[1]:
        extra = vacant_rows(count, slot, atype, vacant[:, :, 1:])
    vectors = env[:, 1:]
    index = None
    if keep is not None:
        (index,) = xp.nonzero(keep)
        dst = xp_take_rows(dst, index)
        vectors = xp_take_rows(vectors, index)
        count = segment_sum(xp.ones_like(dst), dst, count.shape[0])
    if extra is None:
        return AngularRows(dst, count, vectors, None, index)

    # Each vacant run has its own companion features before center sorting.
    owner, empty, multiplicity, _ = extra
    if index is None:
        index = xp_index_iota(dst)
    index = xp.concat((index, env.shape[0] + xp_index_iota(owner)))
    centers = xp.concat((dst, owner))
    order = xp.argsort(centers, stable=True)
    weights = xp.concat((xp.ones_like(dst), multiplicity))
    return AngularRows(
        xp_take_rows(centers, order),
        count + segment_sum(xp.ones_like(owner), owner, count.shape[0]),
        xp_take_rows(xp.concat((vectors, empty), axis=0), order),
        xp_take_rows(weights, order),
        xp_take_rows(index, order),
        owner,
    )


def angular_pairs(left: AngularRows, right: AngularRows) -> AngularPairs:
    """Pair two species blocks or form the ordered square of a single block."""
    q, k = grouped_edge_pairs(left.dst, right.count)
    dst = xp_take_rows(left.dst, q)
    a = xp_take_rows(left.vector, q)
    b = xp_take_rows(right.vector, k)
    dot = angular_dot(a, b)
    weight = None
    if left.multiplicity is not None:
        weight = xp_take_rows(left.multiplicity, q)
    if right.multiplicity is not None:
        rhs = xp_take_rows(right.multiplicity, k)
        weight = rhs if weight is None else weight * rhs
    return AngularPairs(q, k, dst, dot, weight)
