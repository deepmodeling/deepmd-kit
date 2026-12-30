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
    xp_sigmoid,
)

from ..dpa4_nn.mlp import (
    SwiGLUMLP,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.nn.network import (
        NativeLayer,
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


def soft_saturate(value: Any, knee: float) -> Any:
    r"""Map every entry through :math:`x/\sqrt{1+(x/x_0)^2}`.

    The map is the identity to first order and bounds its output by the knee
    :math:`x_0`; its slope decays as :math:`|x|^{-3}` far beyond it.

    Parameters
    ----------
    value
        Input tensor in any Array API namespace.
    knee
        Positive saturation ceiling and crossover scale.

    Returns
    -------
    Any
        Bounded tensor with the shape and dtype of ``value``.
    """
    xp = array_api_compat.array_namespace(value)
    knee_scalar = xp.full(
        (), knee, dtype=value.dtype, device=array_api_compat.device(value)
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


def tanh_cap(value: Array, cap: float) -> Array:
    """Apply smooth hyperbolic-tangent cap ``cap * tanh(value / cap)``."""
    xp = array_api_compat.array_namespace(value)
    return cap * xp.tanh(value * (1.0 / cap))


def silu(value: Array) -> Array:
    """Evaluate the SiLU activation ``x * sigmoid(x)`` in the input's Array API namespace."""
    return value * xp_sigmoid(value)


def septic_step(t: Array, xp: Any) -> Array:
    """Evaluate the gradient-safe C^3 septic step ``t^4 (35 - 84t + 70t^2 - 20t^3)`` on ``[0, 1]``."""
    high = t >= 1.0
    interior = (t > 0.0) & (t < 1.0)
    s = xp.where(interior, t, xp.zeros_like(t))
    s2 = s * s
    val = (s2 * s2) * (35.0 + s * (-84.0 + s * (70.0 - 20.0 * s)))
    return xp.where(interior, val, xp.where(high, xp.ones_like(t), xp.zeros_like(t)))


def hill6(x: Array, scale: float, *, complement: bool = False) -> Array:
    """Evaluate the Hill-6 gate or its complement without subtractive cancellation.

    For ``u = x / scale``, the gate and its complement have numerators
    ``u^6`` and ``1`` over the common denominator ``1 + u^6``.
    """
    u = x * (1.0 / scale)
    u2 = u * u
    u6 = u2 * u2 * u2
    return (1.0 if complement else u6) / (1.0 + u6)


def rms_norm(value: Array, eps: float = 1.0e-6) -> Array:
    """Apply root-mean-square normalization along the trailing axis."""
    xp = array_api_compat.array_namespace(value)
    return value / xp.sqrt(xp.mean(value * value, axis=-1, keepdims=True) + eps)


def unit_rms_norm(value: Array) -> Array:
    """Normalize along the trailing axis with a unit floor ``1 / sqrt(1 + mean(x^2))``."""
    xp = array_api_compat.array_namespace(value)
    return value / xp.sqrt(1.0 + xp.mean(value * value, axis=-1, keepdims=True))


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


def rescale_weight(layer: NativeLayer, scale: float) -> None:
    """Scale the initial weight on its device, retaining its storage precision."""
    weight = layer.w
    xp = array_api_compat.array_namespace(weight)
    # NumPy rounds a scalar to the weight dtype before multiplication.
    # An explicit factor preserves that rounding on half-precision devices.
    factor = xp.asarray(
        scale, dtype=weight.dtype, device=array_api_compat.device(weight)
    )
    layer.set_weight("w", weight * factor)


def init_swiglu_unit_var(mlp: SwiGLUMLP, *, out_scale: float = 0.7) -> SwiGLUMLP:
    """Rescale bias-free :class:`SwiGLUMLP` weights to preserve O(1) output variance.

    A multi-layer bias-free SwiGLU with Glorot weights contracts activation RMS
    through consecutive multiplicative ``SiLU(u) * v`` gates. Rescaling the
    layer weights keeps step-0 radial features O(1) and full rank before
    descriptor output statistics are measured.

    Parameters
    ----------
    mlp
        Bias-free :class:`SwiGLUMLP` whose weights are rescaled in place.
    out_scale
        Relative standard-deviation multiplier for the output projection.

    Returns
    -------
    SwiGLUMLP
        The same ``mlp`` instance with rescaled layer weights.
    """
    n_layers = len(mlp.layers)
    for idx, layer in enumerate(mlp.layers):
        d_in, d_out = layer.w.shape
        cur_std = 1.0 / math.sqrt(d_in + d_out)
        if idx == 0:
            target_std = math.sqrt(6.0 / d_in)
        elif idx < n_layers - 1:
            target_std = math.sqrt(3.0 / d_in)
        else:
            target_std = out_scale * math.sqrt(1.0 / d_in)
        rescale_weight(layer, target_std / cur_std)
    return mlp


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
