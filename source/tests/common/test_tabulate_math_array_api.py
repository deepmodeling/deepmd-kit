# SPDX-License-Identifier: LGPL-3.0-or-later
import sys
import unittest

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.compression import tables as tm
from deepmd.dpmodel.nn.network import (
    get_activation_fn,
)

from ..consistent.common import (
    INSTALLED_ARRAY_API_STRICT,
)

if INSTALLED_ARRAY_API_STRICT:
    from ..array_api_strict.common import (
        to_array_api_strict_array,
    )


class TestTabulateMathArrayAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.xbar_np = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float64)
        self.y_np = np.tanh(self.xbar_np)
        self.w_np = np.array([[0.5, 0.6], [0.7, 0.8]], dtype=np.float64)

    def test_linear_and_softplus_extrapolation(self) -> None:
        """Softplus approaches the identity outside the tabulated interval."""
        w = np.array([[1.0, 2.0, 3.0]])
        for name, values in (
            ("linear", [-1.0, 0.0, 1.0]),
            ("softplus", [100.0, 500.0, 1000.0]),
        ):
            x = np.array([values])
            kind = tm.ACTIVATION_TO_FUNCTYPE[name]
            with self.subTest(name=name), np.errstate(over="raise", invalid="raise"):
                y = get_activation_fn(name)(x)
                dy = tm.unaggregated_dy_dx_s(y, w, x, kind)
                dy2 = tm.unaggregated_dy2_dx_s(y, dy, w, x, kind)
                np.testing.assert_allclose(y, x, rtol=0, atol=1e-12)
                np.testing.assert_allclose(dy, w, rtol=0, atol=1e-12)
                np.testing.assert_allclose(dy2, np.zeros_like(x), rtol=0, atol=1e-12)

    def test_activation_derivatives(self) -> None:
        """Check the tabulation derivatives against the network activations."""
        for name in ("tanh", "gelu", "relu", "relu6", "softplus", "sigmoid", "silu"):
            with self.subTest(name=name):
                fn = get_activation_fn(name)
                kind = tm.ACTIVATION_TO_FUNCTYPE[name]
                # Probe the softplus branch point and avoid the ReLU kinks.
                middle = 7.0 if name in ("relu", "relu6") else 0.0
                x = np.array([[-5.0, -0.5, middle, 0.5, 5.0]])
                y = fn(x)
                h = 3e-5
                k = 3e-4 * np.maximum(1.0, np.abs(x))
                dy = (fn(x + h) - fn(x - h)) / (2 * h)
                dy2 = (fn(x + k) - 2 * y + fn(x - k)) / k**2
                np.testing.assert_allclose(
                    tm.grad(x, y, kind), dy, rtol=1e-8, atol=1e-10
                )
                np.testing.assert_allclose(
                    tm.grad_grad(x, y, kind), dy2, rtol=1e-6, atol=1e-8
                )

    @unittest.skipUnless(
        INSTALLED_ARRAY_API_STRICT, "array_api_strict is not installed"
    )
    @unittest.skipUnless(
        sys.version_info >= (3, 9), "array_api_strict doesn't support Python<=3.8"
    )
    def test_array_api_strict_tanh_chain_rule(self) -> None:
        xbar = to_array_api_strict_array(self.xbar_np)
        y = to_array_api_strict_array(self.y_np)
        w = to_array_api_strict_array(self.w_np)

        dy_s = tm.unaggregated_dy_dx_s(y, w, xbar, 1)
        dy2_s = tm.unaggregated_dy2_dx_s(y, dy_s, w, xbar, 1)
        dy = tm.unaggregated_dy_dx(y, w, dy_s, xbar, 1)
        dy2 = tm.unaggregated_dy2_dx(y, w, dy_s, dy2_s, xbar, 1)

        # The first layer takes a scalar. The next layer has a residual
        # connection, so its derivatives include the first layer's terms.
        slope = 1 / np.cosh(self.xbar_np) ** 2
        curvature = -2 * self.y_np * slope
        dy_s_ref = slope * self.w_np[0]
        dy2_s_ref = curvature * self.w_np[0] ** 2
        dy_ref = dy_s_ref + slope * (dy_s_ref @ self.w_np)
        dy2_ref = (
            dy2_s_ref
            + slope * (dy2_s_ref @ self.w_np)
            + curvature * (dy_s_ref @ self.w_np) ** 2
        )

        np.testing.assert_allclose(to_numpy_array(dy_s), dy_s_ref, atol=1e-10)
        np.testing.assert_allclose(to_numpy_array(dy2_s), dy2_s_ref, atol=1e-10)
        np.testing.assert_allclose(to_numpy_array(dy), dy_ref, atol=1e-10)
        np.testing.assert_allclose(to_numpy_array(dy2), dy2_ref, atol=1e-10)

    @unittest.skipUnless(
        INSTALLED_ARRAY_API_STRICT, "array_api_strict is not installed"
    )
    @unittest.skipUnless(
        sys.version_info >= (3, 9), "array_api_strict doesn't support Python<=3.8"
    )
    def test_array_api_strict_sigmoid_and_silu_gradient(self) -> None:
        xbar_np = np.array([[-1000.0, -1.0, 0.0, 1.0, 1000.0]], dtype=np.float64)
        xbar = to_array_api_strict_array(xbar_np)

        stable = tm._stable_sigmoid(xbar)
        silu_grad = tm.grad(xbar, stable, 7)

        stable_ref = 0.5 * (1 + np.tanh(xbar_np / 2))
        silu_grad_ref = stable_ref * (1 + xbar_np * (1 - stable_ref))

        np.testing.assert_allclose(to_numpy_array(stable), stable_ref, atol=1e-10)
        np.testing.assert_allclose(
            to_numpy_array(silu_grad),
            silu_grad_ref,
            atol=1e-10,
        )
