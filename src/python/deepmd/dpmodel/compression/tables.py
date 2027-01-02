# SPDX-License-Identifier: LGPL-3.0-or-later
"""Quintic Hermite tables for scalar descriptor embeddings."""

from __future__ import (
    annotations,
)

import math
from fractions import (
    Fraction,
)
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.precision import (
    get_promoted_dtype,
    get_xp_precision,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    compute_smooth_weight,
)
from deepmd.dpmodel.nn.layers.activation import (
    GELU_CUBIC,
    GELU_SCALE,
    canonical_activation,
    get_activation_fn,
    silu_transition,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_erf,
    xp_sigmoid,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa1.embedding import (
        DescrptBlockSeAtten,
    )
    from deepmd.dpmodel.descriptor.se.embedding import (
        SpeciesSE,
    )
    from deepmd.dpmodel.descriptor.se.se_t_tebd import (
        DescrptBlockSeTTebd,
    )
    from deepmd.dpmodel.nn.layers.network import (
        EmbeddingNet,
    )


def build_tables(
    block: SpeciesSE | DescrptBlockSeAtten | DescrptBlockSeTTebd,
    min_nbor_dist: float,
    extrapolate: float,
    stride_1: float,
    stride_2: float,
    check_frequency: int,
    *,
    angular: bool = False,
) -> tuple[list[Array], list[np.ndarray]]:
    """Tabulate the block's scalar embeddings in checkpoint order.

    The first type varies fastest in a two-dimensional network collection.
    Radial tables depend on the central type only when each ordered pair has
    its own embedding. Angular networks are indexed by the two neighbor
    types and must cover every center. Vacant slots can use any network,
    including the embeddings of excluded pairs.

    Returns
    -------
    list of Array
        Per-network coefficients with shape (intervals, 6 * output_width)
        on the device of the weights.
    list of np.ndarray
        Host metadata containing the lower and upper fine bounds, the outer
        bound, the two strides and the configured frequency. The frequency
        is stored as metadata. Evaluation uses endpoint tangents outside
        the table without periodic range checks.
    """
    if not (
        all(
            math.isfinite(value) and value > 0
            for value in (min_nbor_dist, stride_1, stride_2)
        )
        and math.isfinite(extrapolate)
        and extrapolate >= 1
    ):
        raise ValueError(
            "Tabulation requires a positive finite minimum distance and strides "
            "and a finite extrapolation factor of at least 1, "
            f"got {min_nbor_dist}, {stride_1}, {stride_2}, {extrapolate}."
        )
    avg, scale = block.get_stat_mean_and_stddev()
    mean = to_numpy_array(avg).reshape(block.ntypes, block.nnei, -1)
    std = to_numpy_array(scale).reshape(mean.shape)
    # The native layout and its coefficient arrays share one storage type.
    # Half precision cannot resolve the knots of a typical fine grid.
    dtype = get_promoted_dtype(mean.dtype)
    mean = mean.astype(dtype, copy=False)
    std = std.astype(dtype, copy=False)
    weight = compute_smooth_weight(
        np.asarray(min_nbor_dist, dtype=np.float64), block.rcut_smth, block.rcut
    )
    radius = float(weight) / min_nbor_dist
    networks = block.embeddings
    if angular:
        # The raw angular vector has norm at most sw / r. The largest
        # directional scale and the translated origin bound its normalized
        # norm. Cauchy-Schwarz then bounds every pairwise dot product.
        norm = radius / np.min(std[..., 1:], axis=-1)
        norm += np.linalg.norm(mean[..., 1:] / std[..., 1:], axis=-1)
        upper = np.array([np.ceil(np.max(norm) ** 2)])
        lower = -upper
        stride_1 *= 10
        stride_2 *= 10
    else:
        # Excluded pairs enter at zero. The upper bound must be positive
        # because extrapolation scales this bound multiplicatively.
        lower = np.floor(np.min(-mean[..., 0] / std[..., 0], axis=1, initial=0))
        upper = np.ceil(
            np.max((radius - mean[..., 0]) / std[..., 0], axis=1, initial=1)
        )
        if networks.ndim < 2:
            lower, upper = [min(lower)], [max(upper)]

    grids = [
        _grid(
            float(lo),
            float(hi),
            extrapolate,
            stride_1,
            stride_2,
            check_frequency,
            mean.dtype,
            angular=angular,
        )
        for lo, hi in zip(lower, upper, strict=True)
    ]
    data = []
    info = []
    for index in range(block.ntypes**networks.ndim):
        neighbor, center = divmod(index, block.ntypes)
        if angular and center > neighbor:
            # SE-T evaluates only the upper triangle but retains the other
            # parameter slots so that network and table indices coincide.
            data.append(np.empty(0, dtype=mean.dtype))
            info.append(np.zeros(6, dtype=mean.dtype))
            continue
        knots, bounds = grids[center if len(grids) > 1 else 0]
        data.append(_coefficients(networks[index], knots, dtype))
        info.append(bounds.copy())
    return data, info


def _grid(
    lower: float,
    upper: float,
    extrapolate: float,
    fine: float,
    coarse: float,
    frequency: int,
    dtype: np.dtype,
    *,
    angular: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Place the fine-grid transitions at knots in the stored precision."""
    left = math.ceil(-lower / fine)
    right = math.ceil(upper / fine)
    prefix = 0
    if angular:
        # Both transitions and zero must be knots. A symmetric block has
        # q fine intervals on either side of zero and p coarse intervals
        # in each tail, with p/q = (extrapolate - 1) * fine/coarse.
        ratio = (extrapolate - 1) * fine / coarse
        limit = math.ceil(2 * max(upper, coarse) / fine)
        block = Fraction(ratio).limit_denominator(limit)
        if not math.isclose(float(block), ratio, rel_tol=1e-12):
            raise ValueError(
                f"Angular strides {fine} and {coarse} cannot align with "
                f"extrapolation factor {extrapolate} within the table range"
            )
        blocks = max(1, math.ceil(upper / (block.denominator * fine)))
        prefix = blocks * block.numerator
        left = right = blocks * block.denominator

    # The lookup truncates each region's interval count independently.
    # Round outwards when conversion to the storage dtype loses a row.
    cast = dtype.type
    lo, hi = cast(-left * fine), cast(right * fine)
    end = cast(float(hi) * extrapolate)
    while (hi - lo) / cast(fine) < left + right or (end - hi) / cast(coarse) < prefix:
        hi = np.nextafter(hi, cast(np.inf))
        if angular:
            lo = -hi
        end = cast(float(hi) * extrapolate)
    if int((hi - lo) / cast(fine)) != left + right or (
        angular and int((end - hi) / cast(coarse)) != prefix
    ):
        raise ValueError(
            f"The requested spline intervals cannot be represented in {dtype}. "
            "Increase the strides or the descriptor precision."
        )

    # The last coarse interval may extend beyond the extrapolation point.
    # Native lookup uses the predecessor of that point in the stored dtype.
    # Angular tables retain a right-hand row even without a coarse tail.
    count = 0
    if angular or end > hi:
        count = 1 + int((np.nextafter(end, lo) - hi) / cast(coarse))
    fine_step = float(cast(fine))
    coarse_step = float(cast(coarse))
    knots = np.concatenate(
        (
            np.arange(prefix, dtype=np.float64) * coarse_step - float(end),
            np.arange(left + right, dtype=np.float64) * fine_step + float(lo),
            np.arange(count + 1, dtype=np.float64) * coarse_step + float(hi),
        )
    )
    info = np.array([lo, hi, end, fine, coarse, frequency], dtype=dtype)
    return knots, info


def _coefficients(network: EmbeddingNet, knots: np.ndarray, dtype: np.dtype) -> Array:
    """Match values, slopes and curvatures at both ends of each interval."""
    weight = network.layers[0].w
    xp = array_api_compat.array_namespace(weight)
    device = array_api_compat.device(weight)
    # Form the endpoint differences in double precision before dividing
    # by powers of the interval width, even for single-precision tables.
    x = xp.asarray(knots[:, None], dtype=xp.float64, device=device)
    value, slope, curvature = embedding_derivatives(network, x)
    coeff = xp.stack(
        quintic_coefficients(value, slope, curvature, x[1:] - x[:-1]), axis=-1
    )
    return xp.astype(
        xp.reshape(coeff, (len(knots) - 1, -1)),
        get_xp_precision(xp, dtype.name),
        copy=False,
    )


def quintic_coefficients(
    value: Array, slope: Array, curvature: Array, h: Array | float
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Match the value and first two derivatives at both ends of each interval.

    Knot arrays have shape (S + 1, W). The interval width ``h`` is uniform
    or has shape (S, 1). Each returned coefficient has shape (S, W), in
    ascending powers of the distance from the left knot.
    """
    a0 = value[:-1]
    a1 = slope[:-1]
    a2 = curvature[:-1] * 0.5
    # Remove the quadratic Taylor polynomial at the left endpoint. The
    # remaining three conditions are expressed in the local coordinate x/h.
    dv = value[1:] - a0 - h * (a1 + h * a2)
    ds = h * (slope[1:] - a1 - h * curvature[:-1])
    dc = h**2 * (curvature[1:] - curvature[:-1]) * 0.5
    a3 = (10 * dv - 4 * ds + dc) / h**3
    a4 = (-15 * dv + 7 * ds - 2 * dc) / h**4
    a5 = (6 * dv - 3 * ds + dc) / h**5
    return a0, a1, a2, a3, a4, a5


def embedding_derivatives(
    network: EmbeddingNet, x: Array
) -> tuple[Array, Array, Array]:
    """Evaluate a scalar embedding and its first two derivatives at (n, 1) inputs."""
    xp = array_api_compat.array_namespace(x)
    device = array_api_compat.device(x)
    dx = xp.ones_like(x)
    d2x = xp.zeros_like(x)
    for layer in network.layers:
        w = xp_asarray_nodetach(xp, layer.w, dtype=x.dtype, device=device)
        z = x @ w
        if layer.b is not None:
            z = z + xp_asarray_nodetach(xp, layer.b, dtype=x.dtype, device=device)
        dz = dx @ w
        name = layer.activation_function
        y = get_activation_fn(name)(z)
        slope, curvature = activation_derivatives(name, z, y)
        dy = slope * dz
        d2y = slope * (d2x @ w) + curvature * dz**2
        if layer.idt is not None:
            scale = xp_asarray_nodetach(xp, layer.idt, dtype=x.dtype, device=device)
            y, dy, d2y = y * scale, dy * scale, d2y * scale
        x = layer.add_residual(x, y)
        dx = layer.add_residual(dx, dy)
        d2x = layer.add_residual(d2x, d2y)
    return x, dx, d2x


def activation_derivatives(name: str, x: Array, y: Array) -> tuple[Array, Array]:
    """Return the first two derivatives of an activation with value y at x."""
    xp = array_api_compat.array_namespace(x)
    activation = name
    name = canonical_activation(name)
    if name == "linear":
        return xp.ones_like(x), xp.zeros_like(x)
    if name == "tanh":
        slope = 1 - y * y
        return slope, -2 * y * slope
    if name == "gelu_erf":
        # GELU is x Phi(x), with Phi the standard normal CDF.
        pdf = xp.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + xp_erf(x / math.sqrt(2.0)))
        return cdf + x * pdf, (2.0 - x**2) * pdf
    if name == "gelu":
        # GELU uses x * (1 + tanh(g(x))) / 2 with a cubic argument g.
        t = xp.tanh(GELU_SCALE * (x + GELU_CUBIC * x**3))
        dg = GELU_SCALE * (1 + 3 * GELU_CUBIC * x**2)
        dt = (1 - t**2) * dg
        d2t = (1 - t**2) * (6 * GELU_CUBIC * GELU_SCALE * x - 2 * t * dg**2)
        return 0.5 * (1 + t + x * dt), dt + 0.5 * x * d2t
    if name in ("relu", "relu6"):
        # The network uses clamp for ReLU6, retaining the input at both endpoints.
        active = x > 0 if name == "relu" else (x >= 0) & (x <= 6)
        return xp.astype(active, x.dtype), xp.zeros_like(x)
    if name == "sigmoid":
        slope = y * (1 - y)
        return slope, slope * (1 - 2 * y)
    if name in ("softplus", "silu", "silut"):
        sigmoid = xp_sigmoid(x)
        slope = sigmoid * (1 - sigmoid)
        if name == "softplus":
            return sigmoid, slope
        first = sigmoid + x * slope
        second = slope * (2 + x * (1 - 2 * sigmoid))
        if name == "silu":
            return first, second
        threshold, scale, _ = silu_transition(activation)
        tail = xp.tanh(scale * (x - threshold))
        derivative = scale * (1 - tail**2)
        return (
            xp.where(x < threshold, first, derivative),
            xp.where(x < threshold, second, -2 * scale * tail * derivative),
        )
    raise ValueError(f"Unsupported activation for tabulation: {name}")
