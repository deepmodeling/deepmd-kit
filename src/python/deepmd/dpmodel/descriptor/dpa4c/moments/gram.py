# SPDX-License-Identifier: LGPL-3.0-or-later
"""Orthogonal projections and packed Gram matrices for DPA4C moments."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.tensors.array_api import (
    xp_asarray_nodetach,
)

if TYPE_CHECKING:
    from deepmd.tensors.array_api import (
        Array,
    )


def orthonormal_columns(
    rows: int,
    cols: int,
    rng: np.random.Generator,
    dtype: Any,
    *,
    scale: float = 1.0,
    positive_diagonal: bool = True,
) -> np.ndarray:
    """Draw a ``(rows, cols)`` matrix with orthonormal columns when ``rows >= cols``.

    Uses a reduced QR factorization when ``rows >= cols`` (optionally
    normalizing column signs to a non-negative upper-triangular diagonal) and
    unit-norm columns otherwise.

    Parameters
    ----------
    rows, cols
        Matrix dimensions.
    rng
        NumPy random generator.
    dtype
        Target NumPy dtype.
    scale
        Optional uniform scalar multiplier applied to the orthonormal matrix.
    positive_diagonal
        When ``True``, multiply each column by the sign of the matching
        ``R`` diagonal entry for LAPACK-independent sign determinism.

    Returns
    -------
    numpy.ndarray
        Contiguous array with shape ``(rows, cols)`` and dtype ``dtype``.
    """
    draw = rng.normal(size=(rows, cols))
    if rows >= cols:
        orth, tri = np.linalg.qr(draw, mode="reduced")
        if positive_diagonal:
            sign = np.where(np.diag(tri) < 0.0, -1.0, 1.0)
            mat = orth * sign[None, :]
        else:
            mat = orth
    else:
        mat = draw / np.linalg.norm(draw, axis=0, keepdims=True)
    if scale != 1.0:
        mat = mat * scale
    return np.ascontiguousarray(mat, dtype=dtype)


def half_gram_layout(
    width: int,
    precision_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the isometric upper-triangular Gram index and scale.

    The entries are ordered row by row, so entry zero is always the self-term
    of the leading channel and a caller that does not emit it drops the first
    element of both arrays.

    Parameters
    ----------
    width
        Channel width of the block.
    precision_dtype
        Element type of the emitted scale.

    Returns
    -------
    index
        Flattened Gram coordinates of the upper triangle.
    scale
        Matching isometric scales, ``sqrt(2)`` off the diagonal.
    """
    row, column = np.triu_indices(int(width))
    return (
        (row * int(width) + column).astype(np.int64),
        np.where(row == column, 1.0, math.sqrt(2.0)).astype(precision_dtype),
    )


def half_gram(
    block: Array,
    index: Array,
    scale: Array,
    xp: Any,
) -> Array:
    """Return the Frobenius-isometric upper-triangular channel Gram."""
    device = array_api_compat.device(block)
    width = block.shape[-1]
    gram = xp.reshape(
        xp.matmul(xp.permute_dims(block, (0, 2, 1)), block),
        (block.shape[0], width * width),
    )
    return (
        xp.take(
            gram,
            xp_asarray_nodetach(xp, index, device=device),
            axis=1,
        )
        * xp_asarray_nodetach(xp, scale, device=device)[None, :]
    )
