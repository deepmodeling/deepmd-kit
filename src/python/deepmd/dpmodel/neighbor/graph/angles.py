# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regularized cosines of edge pairs."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import Array

from deepmd.dpmodel.array_api import (
    xp_take_rows,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)

ANGLE_EPS = 1e-6


def graph_angle_cos(
    angle_index: Array | tuple[Array, Array],
    edge_vec: Array,
    eps: float = ANGLE_EPS,
    *,
    length: Array | None = None,
) -> Array:
    """Compute the regularized cosine for each pair of edge vectors.

    Parameters
    ----------
    angle_index
        Edge indices with shape (2, A) or a pair of arrays with shape (A,).
    edge_vec
        Neighbor displacements with shape (E, 3).
    eps
        Added to each norm. The cosine is scaled by ``1 - eps``.
    length
        Optional differentiable norms of ``edge_vec`` with shape (E, 1).

    Returns
    -------
    Array
        Cosines with shape (A,). Padded pairs require masking before reduction.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    if length is None:
        length = safe_for_vector_norm(edge_vec, axis=-1, keepdims=True)
    # Each edge can participate in many pairs. Normalize on the edge axis.
    unit = edge_vec / (length + eps)
    if isinstance(angle_index, tuple):
        first, second = angle_index
    else:
        first, second = angle_index[0, :], angle_index[1, :]
    va = xp_take_rows(unit, first)
    vb = xp_take_rows(unit, second)
    return xp.sum(va * vb, axis=-1) * (1.0 - eps)
