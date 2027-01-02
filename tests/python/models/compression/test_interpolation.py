# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent slope and curvature checks for tabulated embeddings."""

import unittest
from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch
from numpy.polynomial import (
    Polynomial,
)

from deepmd.dpmodel.compression.tables import (
    activation_derivatives,
    build_tables,
    embedding_derivatives,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.dpmodel.nn.layers.activation import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    EmbeddingNet,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.dtypes import (
    numpy_dtype,
)


def _evaluate_embedding(network: EmbeddingNet, points: np.ndarray) -> np.ndarray:
    """Evaluate the uncompressed network at the query precision."""
    inputs = torch.as_tensor(points, device=network[0].w.device)
    return to_numpy_array(deepcopy(network).to(dtype=inputs.dtype)(inputs))


@pytest.mark.parametrize(
    ("precision", "radius", "scale", "stride"),
    [("float16", 0.6, 1.0, 0.001), ("bfloat16", 1.0, 0.095, 0.01)],
)
def test_half_precision_spline_endpoint(
    precision: str, radius: float, scale: float, stride: float
) -> None:
    """A rounded grid must select the correct polynomial at both transitions."""
    descriptor = DescrptSeR(4.0, 3.5, [1], neuron=[2], precision=precision, seed=3)
    descriptor.dstd[...] = scale
    descriptor.enable_compression(radius, 5, stride, 10 * stride)
    tables, info = descriptor.compress_data, descriptor.compress_info
    points = to_numpy_array(info[0][1:3, None]).astype(PRECISION_DICT[precision])
    expected = _evaluate_embedding(descriptor.embeddings[0], points.astype(np.float64))
    result = tabulate_points(tables, info, points)
    np.testing.assert_array_equal(result, expected.astype(points.dtype))
    assert result.dtype == points.dtype


@pytest.mark.parametrize(
    "name",
    [
        "tanh",
        "gelu",
        "gelu_erf",
        "relu",
        "relu6",
        "softplus",
        "sigmoid",
        "silu",
        "silut:2",
        "linear",
    ],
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


def test_relu6_endpoint_derivatives() -> None:
    """The spline matches the clamped network at both exact boundary values."""
    x = np.array([-1e-6, 0.0, 1e-6, 6 - 1e-6, 6.0, 6 + 1e-6])
    slope, curvature = activation_derivatives("relu6", x, np.clip(x, 0, 6))
    np.testing.assert_array_equal(slope, [0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(curvature, np.zeros_like(x))


def test_strict_tanh_chain_rule() -> None:
    """Differentiate the first layer and an equal-width residual connection."""
    xp = pytest.importorskip("array_api_strict")
    network = EmbeddingNet(1, [3, 3], precision="float64", seed=1)
    points = np.array([[-1.0], [0.0], [1.0]])
    values, slope, curvature = embedding_derivatives(network, xp.asarray(points))
    first, second = network.layers
    w1, w2 = to_numpy_array(first.w), to_numpy_array(second.w)
    x = points @ w1 + to_numpy_array(first.b)
    y = np.tanh(x)
    dy = w1 / np.cosh(x) ** 2
    d2y = -2 * y * w1 * dy
    z = y @ w2 + to_numpy_array(second.b)
    dz = dy @ w2
    d2z = d2y @ w2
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


class TestInterpolationBoundaries(unittest.TestCase):
    def test_radial_extrapolation_follows_both_endpoint_tangents(self) -> None:
        """Two quintics joined at x=2 use distinct fine and coarse intervals."""
        table = []
        for origin in (1.0, 1.5, 2.0, 3.0):
            x = Polynomial([origin, 1.0])
            polynomial = (1 + x / 4) ** 5
            if origin >= 2:
                polynomial -= (x - 2) ** 3
            table.append(np.concatenate((polynomial.coef, -2 * polynomial.coef)))
        info = np.array([1.0, 2.0, 4.0, 0.5, 1.0, -1.0])
        points = np.array([0.5, 1.0, 1.25, 1.75, 2.25, 3.25, 4.0, 4.5])
        bounded = np.clip(points, 1.0, 4.0)
        tail = np.maximum(bounded - 2, 0.0)
        values = (1 + bounded / 4) ** 5 - tail**3
        slopes = 1.25 * (1 + bounded / 4) ** 4 - 3 * tail**2
        expected = values + (points - bounded) * slopes
        expected = np.stack((expected, -2 * expected), axis=-1)
        table_arr = np.asarray(table)
        padded = np.vstack((table_arr, np.full((1, table_arr.shape[1]), 9999.0)))
        for view in (table_arr, padded):
            actual = tabulate_points([view], [info], points)
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
        xp = pytest.importorskip("array_api_strict")
        strict_actual = tabulate_points(
            [xp.asarray(padded)], [xp.asarray(info)], xp.asarray(points)
        )
        np.testing.assert_allclose(
            np.asarray(strict_actual), expected, rtol=0.0, atol=1e-12
        )

    def test_angular_tables_cover_all_center_types(self) -> None:
        """Every angular table covers all centers and keeps the origin on the grid."""
        neuron = [4, 8]
        se_t = DescrptSeT(
            4.0, 3.5, [1, 1], neuron=neuron, precision="float32", seed=1234
        )
        tebd = DescrptSeTTebd(
            4.0, 3.5, 2, 2, neuron=neuron, tebd_input_mode="strip", seed=1234
        )
        for descriptor, block, network in (
            (se_t, se_t, se_t.embeddings[(0, 0)]),
            (tebd, tebd.se_ttebd, tebd.se_ttebd.embeddings[0]),
        ):
            with self.subTest(descriptor=type(descriptor).__name__):
                mean, std = descriptor.get_stat_mean_and_stddev()
                std[..., 0] = 0.1
                # A unit vector along z in the second slot of a type-1
                # center has normalized length (1 + 0.25) / 0.25 = 5.
                mean[1, 1, 3] = -0.25
                std[1, 1, 3] = 0.25
                tables, info = build_tables(block, 1.0, 5, 0.01, 0.1, -1, angular=True)
                for coeff, bounds in zip(tables, info, strict=True):
                    if coeff.size:
                        np.testing.assert_array_equal(bounds[:3], [-25, 25, 125])
                points = np.array([[0.0], [1.0], [25.0]], dtype=numpy_dtype(std))
                actual = tabulate_points(tables, info, points, angular=True)
                np.testing.assert_allclose(
                    actual, _evaluate_embedding(network, points), atol=1e-6
                )

    def test_angular_grid_preserves_stored_interval_counts(self) -> None:
        """A double-precision query uses the rows of a single-precision table."""
        descriptor = DescrptSeT(
            4.0, 3.5, [1], neuron=[4, 8], precision="float32", seed=1234
        )
        tables, info = build_tables(descriptor, 1.0, 2, 0.004, 0.04, -1, angular=True)
        points = info[0][:3].astype(np.float64)[:, None]
        actual = tabulate_points(tables, info, points, angular=True)
        expected = _evaluate_embedding(descriptor.embeddings[(0, 0)], points)
        self.assertEqual(actual.dtype, points.dtype)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    def test_angular_interpolation_at_grid_transitions(self) -> None:
        """Fine and coarse knots agree even when strides do not divide the range."""
        descriptor = DescrptSeT(4.0, 3.5, [1], neuron=[4, 8], seed=1234)
        # Sample interval midpoints on the dense grid and exact knots on
        # wider grids to distinguish misplaced rows from interpolation error.
        for fine, coarse, offset in (
            (0.01, 0.1, 0.5),
            (0.3, 3.0, 1.0),
            (0.16, 1.6, 1.0),
            (0.08, 0.5, 1.0),
        ):
            with self.subTest(fine=fine, coarse=coarse):
                tables, info = build_tables(
                    descriptor, 1.0, 5, fine / 10, coarse / 10, -1, angular=True
                )
                lo, hi, end = info[0][:3]
                points = np.array(
                    [
                        [lo - offset * coarse],
                        [np.nextafter(lo, -end)],
                        [lo + offset * fine],
                        [0.0],
                        [np.nextafter(hi, lo)],
                        [hi - offset * fine],
                        [hi + offset * coarse],
                        [end],
                    ]
                )
                expected = _evaluate_embedding(descriptor.embeddings[(0, 0)], points)
                actual = tabulate_points(tables, info, points, angular=True)
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-9)

        # An angular table without coarse tails (extrapolate == 1) extrapolates
        # linearly past both endpoints from its boundary tangents.
        tables, info = build_tables(descriptor, 1.0, 1, 0.001, 0.01, -1, angular=True)
        lo, hi = info[0][:2]
        points = np.array(
            [[lo - 0.25], [lo], [0.0], [np.nextafter(hi, lo)], [hi], [hi + 0.25]]
        )
        bounded = np.clip(points, lo, hi)
        val, slope, _ = embedding_derivatives(descriptor.embeddings[(0, 0)], bounded)
        expected = val + slope * (points - bounded)
        actual = tabulate_points(tables, info, points, angular=True)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-9)

    def test_radial_tables_preserve_embedding_at_fine_boundary(self) -> None:
        """Residual scaling and partial intervals apply on both sides of the boundary."""
        for extrapolate, step, resnet_dt, precision, atol in (
            (1, 0.01, False, "float64", 1e-10),
            (5, 0.03, True, "float64", 1e-10),
            (5, 0.03, False, "float32", 1e-6),
        ):
            descriptor = DescrptSeR(
                4.0,
                3.5,
                [1],
                neuron=[2, 4],
                resnet_dt=resnet_dt,
                precision=precision,
                seed=11,
            )
            descriptor.enable_compression(1.0, extrapolate, step, 10 * step)
            tables, info = descriptor.compress_data, descriptor.compress_info
            lo, hi = to_numpy_array(info[0][:2])
            points = np.array(
                [[0.0], [0.5], [0.995], [1.0], [np.nextafter(hi, lo)], [hi]],
                dtype=numpy_dtype(info[0]),
            )
            np.testing.assert_allclose(
                tabulate_points(tables, info, points),
                _evaluate_embedding(descriptor.embeddings[0], points),
                rtol=0.0,
                atol=atol,
            )

    def test_radial_float32_fine_boundary_continuity(self) -> None:
        """Float32 knots use quantized strides so the fine/coarse transition stays C0."""
        descriptor = DescrptSeR(
            4.0,
            3.5,
            [1],
            neuron=[4, 8],
            activation_function="silu",
            precision="float32",
            seed=11,
        )
        descriptor.dstd[...] = 0.1
        tables, info = build_tables(descriptor, 0.05, 5.0, 0.001, 0.01, -1)
        lo, hi = info[0][:2]
        points = np.array(
            [[np.nextafter(np.float64(hi), np.float64(lo))], [np.float64(hi)]]
        )
        actual = tabulate_points(tables, info, points)
        expected = _evaluate_embedding(descriptor.embeddings[0], points)
        jump = float(np.max(np.abs(actual[1] - actual[0])))
        self.assertLess(jump, 1.5e-6)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2.5e-6)
