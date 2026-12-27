# SPDX-License-Identifier: LGPL-3.0-or-later
import sys
import unittest

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.utils import tabulate_math as tm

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

    @unittest.skipUnless(
        INSTALLED_ARRAY_API_STRICT, "array_api_strict is not installed"
    )
    @unittest.skipUnless(
        sys.version_info >= (3, 9), "array_api_strict doesn't support Python<=3.8"
    )
    def test_chain_rule_helpers_array_api_strict_consistent_with_numpy(self) -> None:
        xbar = to_array_api_strict_array(self.xbar_np)
        y = to_array_api_strict_array(self.y_np)
        w = to_array_api_strict_array(self.w_np)

        dy_s = tm.unaggregated_dy_dx_s(y, w, xbar, 1)
        dy2_s = tm.unaggregated_dy2_dx_s(y, dy_s, w, xbar, 1)
        dy = tm.unaggregated_dy_dx(y, w, dy_s, xbar, 1)
        dy2 = tm.unaggregated_dy2_dx(y, w, dy_s, dy2_s, xbar, 1)

        dy_s_ref = tm.unaggregated_dy_dx_s(self.y_np, self.w_np, self.xbar_np, 1)
        dy2_s_ref = tm.unaggregated_dy2_dx_s(
            self.y_np,
            dy_s_ref,
            self.w_np,
            self.xbar_np,
            1,
        )
        dy_ref = tm.unaggregated_dy_dx(
            self.y_np,
            self.w_np,
            dy_s_ref,
            self.xbar_np,
            1,
        )
        dy2_ref = tm.unaggregated_dy2_dx(
            self.y_np,
            self.w_np,
            dy_s_ref,
            dy2_s_ref,
            self.xbar_np,
            1,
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
    def test_stable_sigmoid_and_silu_grad_array_api_strict_consistent_with_numpy(
        self,
    ) -> None:
        xbar_np = np.array([[-1000.0, -1.0, 0.0, 1.0, 1000.0]], dtype=np.float64)
        xbar = to_array_api_strict_array(xbar_np)

        stable = tm._stable_sigmoid(xbar)
        silu_grad = tm.grad(xbar, stable, 7)

        stable_ref = tm._stable_sigmoid(xbar_np)
        silu_grad_ref = tm.grad(xbar_np, stable_ref, 7)

        np.testing.assert_allclose(to_numpy_array(stable), stable_ref, atol=1e-10)
        np.testing.assert_allclose(
            to_numpy_array(silu_grad),
            silu_grad_ref,
            atol=1e-10,
        )

    def test_chain_rule_helpers_with_idt_match_finite_difference(self) -> None:
        w0 = np.array([[0.6, -0.4]], dtype=np.float64)
        b0 = np.array([[0.15, -0.25]], dtype=np.float64)
        idt0 = np.array([[0.12, 0.08]], dtype=np.float64)
        w1 = np.array(
            [[0.3, -0.5, 0.2, 0.4], [-0.2, 0.7, -0.3, 0.1]],
            dtype=np.float64,
        )
        b1 = np.array([[0.05, -0.1, 0.2, -0.05]], dtype=np.float64)
        idt1 = np.array([[0.09, 0.14, 0.11, 0.07]], dtype=np.float64)

        def forward_two_layer(s_col: np.ndarray) -> np.ndarray:
            xbar = s_col @ w0 + b0
            act0 = np.tanh(xbar)
            y0 = act0 * idt0 + np.concatenate([s_col, s_col], axis=1)
            ybar = y0 @ w1 + b1
            act1 = np.tanh(ybar)
            return act1 * idt1 + np.concatenate([y0, y0], axis=1)

        s_col = np.array([[-0.35], [0.2], [0.85]], dtype=np.float64)
        xbar = s_col @ w0 + b0
        act0 = np.tanh(xbar)
        dy0 = tm.unaggregated_dy_dx_s(act0, w0, xbar, 1) * idt0 + np.ones(
            (1, 2), dtype=np.float64
        )
        dy2_0 = tm.unaggregated_dy2_dx_s(act0, dy0, w0, xbar, 1) * idt0
        y0 = act0 * idt0 + np.concatenate([s_col, s_col], axis=1)

        ybar = y0 @ w1 + b1
        act1 = np.tanh(ybar)
        dy1 = tm.unaggregated_dy_dx(act1, w1, dy0, ybar, 1, idt=idt1)
        dy2_1 = tm.unaggregated_dy2_dx(act1, w1, dy0, dy2_0, ybar, 1, idt=idt1)

        eps1 = 1e-6
        eps2 = 1e-4
        fd_dy1 = (forward_two_layer(s_col + eps1) - forward_two_layer(s_col - eps1)) / (
            2.0 * eps1
        )
        fd_dy2_1 = (
            forward_two_layer(s_col + eps2)
            - 2.0 * forward_two_layer(s_col)
            + forward_two_layer(s_col - eps2)
        ) / (eps2 * eps2)

        np.testing.assert_allclose(dy1, fd_dy1, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(dy2_1, fd_dy2_1, rtol=1e-6, atol=1e-7)

        if INSTALLED_ARRAY_API_STRICT and sys.version_info >= (3, 9):
            dy1_strict = tm.unaggregated_dy_dx(
                to_array_api_strict_array(act1),
                to_array_api_strict_array(w1),
                to_array_api_strict_array(dy0),
                to_array_api_strict_array(ybar),
                1,
                idt=to_array_api_strict_array(idt1),
            )
            dy2_strict = tm.unaggregated_dy2_dx(
                to_array_api_strict_array(act1),
                to_array_api_strict_array(w1),
                to_array_api_strict_array(dy0),
                to_array_api_strict_array(dy2_0),
                to_array_api_strict_array(ybar),
                1,
                idt=to_array_api_strict_array(idt1),
            )
            np.testing.assert_allclose(to_numpy_array(dy1_strict), dy1, atol=1e-12)
            np.testing.assert_allclose(to_numpy_array(dy2_strict), dy2_1, atol=1e-12)

    def test_shared_derivative_helper_matches_split_and_avoids_duplicate_matmuls(
        self,
    ) -> None:
        from unittest.mock import (
            patch,
        )

        from deepmd.dpmodel.descriptor.se_e2_a import (
            DescrptSeA,
        )

        rng = np.random.default_rng(7)
        length = 5
        size = 4
        for width in (size, 2 * size, 3 * size):
            w = rng.normal(size=(size, width))
            dy_in = rng.normal(size=(length, size))
            dy2_in = rng.normal(size=(length, size))
            ybar = rng.normal(size=(length, width))
            act = np.tanh(ybar)
            for idt in (None, rng.uniform(0.05, 0.25, size=(1, width))):
                with self.subTest(width=width, has_idt=(idt is not None)):
                    dy_ref = tm.unaggregated_dy_dx(act, w, dy_in, ybar, 1, idt=idt)
                    dy2_ref = tm.unaggregated_dy2_dx(
                        act, w, dy_in, dy2_in, ybar, 1, idt=idt
                    )
                    dy_shared, dy2_shared = tm._unaggregated_dy_and_dy2_dx(
                        act, w, dy_in, dy2_in, ybar, 1, idt=idt
                    )
                    np.testing.assert_allclose(dy_shared, dy_ref, atol=1e-14)
                    np.testing.assert_allclose(dy2_shared, dy2_ref, atol=1e-14)

                    if INSTALLED_ARRAY_API_STRICT and sys.version_info >= (3, 9):
                        idt_strict = (
                            None if idt is None else to_array_api_strict_array(idt)
                        )
                        dy_s, dy2_s = tm._unaggregated_dy_and_dy2_dx(
                            to_array_api_strict_array(act),
                            to_array_api_strict_array(w),
                            to_array_api_strict_array(dy_in),
                            to_array_api_strict_array(dy2_in),
                            to_array_api_strict_array(ybar),
                            1,
                            idt=idt_strict,
                        )
                        np.testing.assert_allclose(
                            to_numpy_array(dy_s), dy_ref, atol=1e-14
                        )
                        np.testing.assert_allclose(
                            to_numpy_array(dy2_s), dy2_ref, atol=1e-14
                        )

        # For [25, 50, 100], sharing dy @ W across first and second derivatives
        # performs 7 matmuls total (1 in layer 0 + 3 each in layers 1 and 2)
        # instead of 9.
        descrpt = DescrptSeA(
            rcut=4.0,
            rcut_smth=3.5,
            sel=[1, 1],
            neuron=[25, 50, 100],
            axis_neuron=4,
            resnet_dt=True,
            precision="float64",
            seed=1234,
        )
        tab = tm.DPTabulate(
            descrpt,
            [25, 50, 100],
            type_one_side=True,
            exclude_types=[],
            activation_fn="tanh",
        )
        xx = np.linspace(0.1, 1.0, 6, dtype=np.float64)
        orig_matmul = np.matmul
        matmul_calls = 0

        def counting_matmul(*args: object, **kwargs: object) -> object:
            nonlocal matmul_calls
            matmul_calls += 1
            return orig_matmul(*args, **kwargs)

        with patch.object(np, "matmul", side_effect=counting_matmul):
            tab._make_data(xx, 0)
        self.assertEqual(matmul_calls, 7)
