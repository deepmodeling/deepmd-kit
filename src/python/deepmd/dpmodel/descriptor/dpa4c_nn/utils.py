# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared numerical and initialization helpers for DPA4C submodules."""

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

from deepmd.dpmodel.array_api import (
    xp_asarray_nodetach,
)

from .mlp import (
    SwiGLUMLP,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )


def deserialize_projection(target: Any, record: dict | None, name: str) -> Any:
    """Require the restored projection to implement the configured map."""
    if target is None and record is None:
        return None
    if target is None or not isinstance(record, dict):
        raise ValueError(f"Unexpected or missing projection for {name}.")
    loaded = type(target).deserialize(record)
    if isinstance(target, SwiGLUMLP):
        if (
            loaded.mlp_layers != target.mlp_layers
            or loaded.output_scale != target.output_scale
        ):
            raise ValueError(f"Invalid mlp_layers or output scale for {name}.")
        return loaded
    if loaded.w.shape != target.w.shape:
        raise ValueError(
            f"Invalid shape for {name}.w: expected {target.w.shape}, got {loaded.w.shape}."
        )
    if (loaded.b is None) != (target.b is None):
        raise ValueError(f"Invalid bias for {name}.")
    if (
        loaded.activation_function != target.activation_function
        or loaded.resnet != target.resnet
        or (loaded.idt is None) != (target.idt is None)
    ):
        raise ValueError(f"Invalid activation, residual or timestep for {name}.")
    return loaded


def soft_saturate(value: Any, knee: float | Array) -> Any:
    r"""Map every entry through :math:`x/\sqrt{1+(x/x_0)^2}`.

    The map is the identity to first order and bounds its output by the knee
    :math:`x_0`; its slope decays as :math:`|x|^{-3}` far beyond it.

    Parameters
    ----------
    value
        Input tensor in any Array API namespace.
    knee
        Positive saturation ceiling as a number or a zero-dimensional array.

    Returns
    -------
    Any
        Bounded tensor with the shape and dtype of ``value``.
    """
    xp = array_api_compat.array_namespace(value)
    device = array_api_compat.device(value)
    knee_scalar = (
        xp.full((), knee, dtype=value.dtype, device=device)
        if isinstance(knee, (float, int))
        else xp_asarray_nodetach(xp, knee, dtype=value.dtype, device=device)
    )
    # Rescale by max(|x|, x_0) so squaring stays finite in half precision.
    # Selecting the sign branches directly with ``where`` avoids ``abs`` and
    # ``maximum``, whose symbolic first derivative in PyTorch (``aten.sgn``)
    # queries concrete tensor sizes during second-order backward and
    # specializes dynamic node and edge axes.
    scale = xp.where(
        value >= knee_scalar,
        value,
        xp.where(value <= -knee_scalar, -value, knee_scalar),
    )
    scaled_value = value / scale
    scaled_knee = knee_scalar / scale
    return (
        knee_scalar
        * scaled_value
        / xp.sqrt(scaled_value * scaled_value + scaled_knee * scaled_knee)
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
