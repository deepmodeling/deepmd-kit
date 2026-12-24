# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from unittest.mock import (
    patch,
)

import torch

from deepmd.pt.optimizer.utils.triton_runtime import (
    TRITON_AVAILABLE,
)
from deepmd.pt_expt.train.gradient import (
    NonFiniteGradGuard,
    clip_grad_norm_,
    compute_grad_norm_,
)


class TestClipGradNorm(unittest.TestCase):
    def test_clips_to_max_norm(self) -> None:
        p = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        p.grad = torch.tensor([2.0], device="cpu")
        norm = clip_grad_norm_([p], max_norm=1.0)

        self.assertTrue(torch.isfinite(norm))
        self.assertAlmostEqual(p.grad.item(), 1.0, places=5)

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
        for stable in (True, False):
            with self.subTest(stable=stable):
                empty_norm = clip_grad_norm_([empty], max_norm=1.0, stable=stable)
                self.assertEqual(empty_norm.item(), 0.0)
                scalar.grad = torch.tensor([2.0], device="cpu")
                norm = clip_grad_norm_([empty, scalar], max_norm=1.0, stable=stable)
                self.assertAlmostEqual(norm.item(), 2.0, places=5)
                self.assertAlmostEqual(scalar.grad.item(), 1.0, places=5)

    def test_stable_norm_survives_float32_overflow(self) -> None:
        # A single parameter whose gradient sum-of-squares overflows float32 is
        # still clipped via the scaled reduction rather than aborting.
        p = torch.nn.Parameter(torch.zeros(128, dtype=torch.float32, device="cpu"))
        p.grad = torch.full(
            (128,), 1.0e19, dtype=torch.float32, device="cpu", requires_grad=True
        )

        norm, coef = compute_grad_norm_([p], max_norm=2.0)
        self.assertFalse(norm.requires_grad or coef.requires_grad)
        total_norm = clip_grad_norm_([p], max_norm=2.0)  # stable=True (default)
        self.assertFalse(total_norm.requires_grad)
        clipped_norm = torch.linalg.vector_norm(p.grad.double())

        self.assertEqual(total_norm.dtype, torch.float64)
        self.assertTrue(torch.isfinite(total_norm))
        self.assertAlmostEqual(clipped_norm.item(), 2.0, places=5)

    @unittest.skipUnless(TRITON_AVAILABLE, "CUDA Triton gradient reduction")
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
                norm, coef = compute_grad_norm_(active, 2.0)
                torch.testing.assert_close(norm, expected, rtol=1e-12, atol=0)
                torch.testing.assert_close(
                    coef, (2.0 / (expected + 1e-6)).clamp_max(1), rtol=1e-12, atol=0
                )
                for p, grad in zip(active, grads, strict=True):
                    torch.testing.assert_close(p.grad.double(), grad, rtol=0, atol=0)
                torch.testing.assert_close(
                    compute_grad_norm_(active, 2.0)[0], norm, rtol=0, atol=0
                )
        for value in (float("inf"), float("nan")):
            params[1].grad[0] = value
            norm, _ = compute_grad_norm_(params, 2.0)
            torch.testing.assert_close(norm, norm.new_tensor(value), equal_nan=True)

        double = torch.nn.Parameter(torch.empty(2, dtype=torch.float64, device="cuda"))
        double.grad = double.new_tensor([3e200, 4e200])
        norm, _ = compute_grad_norm_([double], 2.0)
        torch.testing.assert_close(norm, double.new_tensor(5e200))

    def test_sharded_path_clips_finite_grads(self) -> None:
        # The non-stable branch (sharded DTensor grads under FSDP2) still clips
        # ordinary replicated gradients correctly.
        p = torch.nn.Parameter(torch.zeros(1, device="cpu"))
        p.grad = torch.tensor([4.0], device="cpu")

        norm = clip_grad_norm_([p], max_norm=1.0, stable=False)

        self.assertTrue(torch.isfinite(norm))
        self.assertAlmostEqual(p.grad.item(), 1.0, places=5)

    def test_nonfinite_grad_is_deferred_to_guard(self) -> None:
        for stable in (True, False):
            for grad_value in (float("nan"), float("inf")):
                with self.subTest(stable=stable, grad_value=grad_value):
                    p = torch.nn.Parameter(torch.zeros(4, device="cpu"))
                    p.grad = torch.full((4,), grad_value, device="cpu")

                    total_norm = clip_grad_norm_([p], max_norm=1.0, stable=stable)

                    self.assertFalse(torch.isfinite(total_norm))
                    guard = NonFiniteGradGuard()
                    guard.update(total_norm)
                    with self.assertRaisesRegex(RuntimeError, "p"):
                        guard.raise_if_nonfinite(lambda: [("p", p)])


class TestNonFiniteGradGuard(unittest.TestCase):
    @staticmethod
    def _named(grad_value: float):
        p = torch.nn.Parameter(torch.zeros(2, device="cpu"))
        p.grad = torch.full((2,), grad_value, device="cpu")
        return lambda: [("layer.weight", p)]

    def test_finite_norms_do_not_raise(self) -> None:
        guard = NonFiniteGradGuard()
        guard.update(torch.tensor(1.0, device="cpu"))
        guard.update(torch.tensor(3.0, device="cpu"))
        guard.raise_if_nonfinite(self._named(1.0))

    def test_no_update_is_noop(self) -> None:
        NonFiniteGradGuard().raise_if_nonfinite(self._named(1.0))

    def test_remote_failure_is_agreed_before_diagnostics(self) -> None:
        # Even a rank with no local update must join the agreement. In FSDP,
        # accessing the gradients for diagnostics may itself be collective.
        guard = NonFiniteGradGuard()
        events = []

        def agree(gathered, local_flag):
            self.assertFalse(local_flag)
            events.append("agree")
            gathered[:] = [False, True]

        def named_parameters():
            events.append("diagnostics")
            return self._named(1.0)()

        with (
            patch("deepmd.pt_expt.train.gradient.dist.get_world_size", return_value=2),
            patch(
                "deepmd.pt_expt.train.gradient.dist.all_gather_object",
                side_effect=agree,
            ),
            self.assertRaisesRegex(RuntimeError, "Non-finite gradient norm"),
        ):
            guard.raise_if_nonfinite(named_parameters, synchronize=True)
        self.assertEqual(events, ["agree", "diagnostics"])

    def test_reports_offending_parameter(self) -> None:
        guard = NonFiniteGradGuard()
        guard.update(torch.tensor(float("nan"), device="cpu"))
        with self.assertRaisesRegex(RuntimeError, "layer.weight"):
            guard.raise_if_nonfinite(self._named(float("nan")))

    def test_reports_reduction_overflow(self) -> None:
        # The norm was flagged non-finite, yet every individual gradient is
        # currently finite, so the message reports the deferred diagnostic state.
        guard = NonFiniteGradGuard()
        guard.update(torch.tensor(float("inf"), device="cpu"))
        with self.assertRaisesRegex(RuntimeError, "checkpoint interval"):
            guard.raise_if_nonfinite(self._named(1.0))

    def test_resets_after_check(self) -> None:
        guard = NonFiniteGradGuard()
        guard.update(torch.tensor(float("inf"), device="cpu"))
        with self.assertRaises(RuntimeError):
            guard.raise_if_nonfinite(self._named(1.0))
        # The flag is cleared on inspection, so a later finite interval is clean.
        guard.update(torch.tensor(1.0, device="cpu"))
        guard.raise_if_nonfinite(self._named(1.0))


if __name__ == "__main__":
    unittest.main()
