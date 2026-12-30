# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent slope and curvature checks for tabulated embeddings."""

import numpy as np
import pytest

from deepmd.dpmodel.compression.tables import (
    activation_derivatives,
    embedding_derivatives,
)
from deepmd.dpmodel.nn.network import (
    EmbeddingNet,
    get_activation_fn,
)


@pytest.mark.parametrize(
    "name", ["tanh", "gelu", "relu", "relu6", "softplus", "sigmoid", "silu", "linear"]
)
def test_activation_derivatives(name: str) -> None:
    """Probe the softplus branch point and avoid the ReLU kinks."""
    fn = get_activation_fn(name)
    middle = 7.0 if name in ("relu", "relu6") else 0.0
    x = np.array([[-5.0, -0.5, middle, 0.5, 5.0]])
    y = fn(x)
    slope, curvature = activation_derivatives(name, x, y)
    h = 3e-5
    k = 3e-4 * np.maximum(1.0, np.abs(x))
    dy = (fn(x + h) - fn(x - h)) / (2 * h)
    dy2 = (fn(x + k) - 2 * y + fn(x - k)) / k**2
    np.testing.assert_allclose(slope, dy, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(curvature, dy2, rtol=1e-6, atol=1e-8)


def test_strict_tanh_chain_rule() -> None:
    """Differentiate the first layer and an equal-width residual connection."""
    xp = pytest.importorskip("array_api_strict")
    network = EmbeddingNet(1, [3, 3], precision="float64", seed=1)
    points = np.array([[-1.0], [0.0], [1.0]])
    values, slope, curvature = embedding_derivatives(network, xp.asarray(points))
    first, second = network.layers
    x = points @ first.w + first.b
    y = np.tanh(x)
    dy = first.w / np.cosh(x) ** 2
    d2y = -2 * y * first.w * dy
    z = y @ second.w + second.b
    dz = dy @ second.w
    d2z = d2y @ second.w
    np.testing.assert_allclose(values, y + np.tanh(z), atol=1e-10)
    np.testing.assert_allclose(slope, dy + dz / np.cosh(z) ** 2, atol=1e-10)
    np.testing.assert_allclose(
        curvature,
        d2y + (d2z - 2 * np.tanh(z) * dz**2) / np.cosh(z) ** 2,
        atol=1e-10,
    )


def test_strict_extrapolation_derivatives() -> None:
    """Softplus and SiLU tend to the identity at large positive inputs."""
    xp = pytest.importorskip("array_api_strict")
    points = np.array([[-1000.0, -1.0, 0.0, 1.0, 1000.0]])
    x = xp.asarray(points)
    sigmoid = 0.5 * (1 + np.tanh(points / 2))
    with np.errstate(over="raise", invalid="raise"):
        value = get_activation_fn("softplus")(x)
        slope, curvature = activation_derivatives("softplus", x, value)
        silu, _ = activation_derivatives("silu", x, xp.asarray(points * sigmoid))
    np.testing.assert_allclose(value[..., -1], 1000.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(slope, sigmoid, rtol=0, atol=1e-12)
    np.testing.assert_allclose(curvature, sigmoid * (1 - sigmoid), rtol=0, atol=1e-12)
    np.testing.assert_allclose(silu, sigmoid * (1 + points * (1 - sigmoid)), atol=1e-10)
