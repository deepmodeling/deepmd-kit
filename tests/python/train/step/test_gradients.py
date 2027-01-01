# SPDX-License-Identifier: LGPL-3.0-or-later
"""Gradient clipping and nonfinite gradient diagnostics."""

import unittest
from decimal import (
    Decimal,
)
from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.execution.kernels.device.nv.launch.policy import (
    triton_available,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.gradients.clipping import (
    clip_grad_norm_,
    prepare_gradient_scale_,
)
from deepmd.train.gradients.reduction import (
    GradientReduction,
)


def test_failed_gradient_reduction_stops_before_update() -> None:
    """A failed collective leaves the local gradient available for diagnosis."""
    parameter = torch.nn.Parameter(torch.ones(2, 3))
    gradient = parameter.grad = torch.ones_like(parameter)
    with patch.object(torch.distributed, "get_world_size", return_value=2):
        reducer = GradientReduction([parameter], 0, parameter.device)
    with (
        patch.object(
            torch.distributed,
            "all_reduce",
            side_effect=RuntimeError("failed all-reduce"),
        ),
        pytest.raises(RuntimeError, match="failed all-reduce"),
    ):
        reducer.average([1], {})
    assert parameter.grad is gradient
    torch.testing.assert_close(gradient, torch.ones_like(gradient))


@pytest.mark.parametrize(
    ("dtype", "magnitude", "limit"),
    [
        (torch.float16, 65000.0, 1e-3),
        (torch.float32, 1e38, 1e-8),
        (torch.float64, 1e308, 1e-16),
    ],
)
def test_clipping_with_unrepresentable_multiplier(
    dtype: torch.dtype, magnitude: float, limit: float
) -> None:
    """The clipped components fit even when the multiplier rounds to zero."""
    p = torch.nn.Parameter(torch.empty(2, dtype=dtype, device=default_device()))
    p.grad = p.new_tensor([magnitude, -magnitude])
    clip_grad_norm_([p], limit)
    # Round the analytical component only once at the target precision.
    value = Decimal.from_float(magnitude)
    norm = Decimal(2).sqrt() * value
    component = float(Decimal.from_float(limit) * value / (norm + Decimal("1e-6")))
    expected = p.new_tensor([component, -component])
    torch.testing.assert_close(p.grad, expected, atol=0, rtol=torch.finfo(dtype).eps)


class TestClipGradNorm(unittest.TestCase):
    def test_leaves_small_gradients_unchanged(self) -> None:
        p = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        p.grad = torch.tensor([0.5], device="cpu")
        norm = clip_grad_norm_([p], max_norm=1.0)

        self.assertTrue(torch.isfinite(norm))
        self.assertAlmostEqual(p.grad.item(), 0.5, places=5)

    def test_empty_parameters(self) -> None:
        norm = clip_grad_norm_([], max_norm=1.0)

        self.assertEqual(norm.item(), 0.0)

    def test_ignores_empty_gradient_tensors(self) -> None:
        empty = torch.nn.Parameter(torch.empty(0, device="cpu"))
        empty.grad = torch.empty(0, device="cpu")
        scalar = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        empty_norm = clip_grad_norm_([empty], max_norm=1.0)
        self.assertEqual(empty_norm.item(), 0.0)
        scalar.grad = torch.tensor([2.0], device="cpu")
        norm = clip_grad_norm_([empty, scalar], max_norm=1.0)
        self.assertAlmostEqual(norm.item(), 2.0, places=5)
        self.assertAlmostEqual(scalar.grad.item(), 1.0, places=5)

    def test_stable_norm_survives_float32_overflow(self) -> None:
        # A single parameter whose gradient sum-of-squares overflows float32 is
        # still clipped via the scaled reduction rather than aborting.
        p = torch.nn.Parameter(torch.zeros(128, dtype=torch.float32, device="cpu"))
        p.grad = torch.full(
            (128,), 1.0e19, dtype=torch.float32, device="cpu", requires_grad=True
        )

        norm, coef = prepare_gradient_scale_([p], max_norm=2.0)
        self.assertFalse(norm.requires_grad or coef.requires_grad)
        total_norm = clip_grad_norm_([p], max_norm=2.0)
        self.assertFalse(total_norm.requires_grad)
        clipped_norm = torch.linalg.vector_norm(p.grad.double())

        self.assertEqual(total_norm.dtype, torch.float64)
        self.assertTrue(torch.isfinite(total_norm))
        self.assertAlmostEqual(clipped_norm.item(), 2.0, places=5)

        p.grad = torch.zeros_like(p)
        tiny = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        tiny.grad = torch.full_like(tiny, 1e-200)
        total_norm = clip_grad_norm_([p, tiny], max_norm=2.0)
        self.assertEqual(total_norm.item(), 1e-200)
        self.assertEqual(tiny.grad.item(), 1e-200)

    @pytest.mark.cuda_ci
    @unittest.skipUnless(
        triton_available(torch.device("cuda")), "CUDA Triton gradient reduction"
    )
    def test_cuda_gradient_range(self) -> None:
        params = []
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for length in (4099, 73):
                p = torch.nn.Parameter(torch.empty(length, device="cuda", dtype=dtype))
                p.grad = torch.randn_like(p)
                params.append(p)
        for magnitude in (1e-35, 1e35):
            for p in params[-2:]:
                p.grad.fill_(magnitude)
            for active in (params[-2:], params):
                grads = [p.grad.double() for p in active]
                expected = torch.linalg.vector_norm(torch.cat(grads))
                norm, coef = prepare_gradient_scale_(active, 2.0)
                torch.testing.assert_close(norm, expected, rtol=1e-12, atol=0)
                torch.testing.assert_close(
                    coef, (2.0 / (expected + 1e-6)).clamp_max(1), rtol=1e-12, atol=0
                )
                for p, grad in zip(active, grads, strict=True):
                    torch.testing.assert_close(p.grad.double(), grad, rtol=0, atol=0)
                torch.testing.assert_close(
                    prepare_gradient_scale_(active, 2.0)[0], norm, rtol=0, atol=0
                )
        for value in (float("inf"), float("nan")):
            params[1].grad[0] = value
            with self.assertRaisesRegex(FloatingPointError, "Non-finite gradient norm"):
                prepare_gradient_scale_(params, 2.0)

        double = torch.nn.Parameter(torch.empty(2, dtype=torch.float64, device="cuda"))
        double.grad = double.new_tensor([3e200, 4e200])
        norm, _ = prepare_gradient_scale_([double], 2.0)
        torch.testing.assert_close(norm, double.new_tensor(5e200))

    def test_remote_overflow_stops_clipping(self) -> None:
        p = torch.nn.Parameter(torch.ones(4, device="cpu"))
        p.grad = torch.ones_like(p)

        def remote_failure(flag: torch.Tensor, op: torch.distributed.ReduceOp) -> None:
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            self.assertFalse(flag.any())
            flag[0] = True

        with (
            patch.object(torch.distributed, "all_reduce", side_effect=remote_failure),
            self.assertRaisesRegex(FloatingPointError, "Non-finite gradient norm"),
        ):
            clip_grad_norm_([p], max_norm=1.0, synchronize=True)
        torch.testing.assert_close(p.grad, torch.ones_like(p))

    def test_unrepresentable_norm_preserves_gradients(self) -> None:
        p = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64, device="cpu"))
        for value in (float("nan"), float("inf"), 1e308):
            original = torch.full_like(p, value)
            p.grad = original.clone()
            with self.assertRaisesRegex(FloatingPointError, "Non-finite gradient norm"):
                clip_grad_norm_([p], max_norm=1.0)
            torch.testing.assert_close(p.grad, original, equal_nan=True, rtol=0, atol=0)
