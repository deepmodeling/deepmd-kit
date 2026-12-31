# SPDX-License-Identifier: LGPL-3.0-or-later
"""GPU regressions for full-batch fitting energy and gradient invariance.

Exercises both the separate per-layer CUDA operators (``graph_fitting`` and
``graph_fitting_backward``) and the fused energy/gradient operator
(``graph_fitting_energy_gradient``). Fused cases explicitly query and assert
``graph_fitting_route_rule`` so they never pass via a silent per-layer fallback
when a device or build does not serve the fused kernel, while per-layer tests
continue to run unconditionally on any CUDA fitting build.

For standalone SDK checks, select the library with ``DEEPMD_TEST_OP_LIBRARY``
before starting this module in a clean Python process.
"""

import os
import unittest
from collections.abc import (
    Callable,
)
from concurrent.futures import (
    ThreadPoolExecutor,
)
from pathlib import (
    Path,
)
from threading import (
    Barrier,
)

import torch

if __name__ == "__main__" and os.environ.get("DEEPMD_TEST_OP_LIBRARY"):
    library = Path(os.environ["DEEPMD_TEST_OP_LIBRARY"]).resolve(strict=True)
    if hasattr(torch.ops.deepmd, "enable_mpi"):
        raise RuntimeError(
            f"PyTorch operators already registered before loading {library}"
        )
    torch.ops.load_library(str(library))

from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
    PER_LAYER,
    ROUTE_TABLE_MAGIC,
)
from deepmd.execution.kernels.fitting.graph import (
    SWIGLU,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)


def _has_fitting_cuda_kernels() -> bool:
    return all(
        has_op(name, "cuda", allow_composite=False)
        for name in (
            "graph_fitting",
            "graph_fitting_backward",
            "graph_fitting_energy_gradient",
            "graph_fitting_route_rule",
        )
    )


@unittest.skipUnless(
    torch.cuda.is_available() and _has_fitting_cuda_kernels(),
    "requires CUDA and the optional fitting CUDA kernels",
)
class TestGraphFittingBatchInvariant(unittest.TestCase):
    """Check the entire feature matrix, residual backward, and stream ownership."""

    def setUp(self):
        self.device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=self.device).manual_seed(20260917)
        options = {
            "generator": generator,
            "device": self.device,
            "dtype": torch.float32,
        }
        self.x = torch.randn(1087, 144, **options) * 0.2
        self.types = torch.arange(1087, device=self.device, dtype=torch.int64) % 6
        self.weights = [
            torch.randn(a, b, **options) * 0.04
            for a, b in [(144, 192), (192, 192), (192, 192)]
        ]
        self.biases = [torch.randn(192, **options) * 0.03 for _ in range(3)]
        self.head = torch.randn(192, **options) * 0.04
        self.head_bias = torch.full(
            (1,), 0.125, device=self.device, dtype=torch.float32
        )
        self.atomic_bias = torch.arange(6, dtype=torch.float64, device=self.device)

    def _route_rule(self, run_nodes: int, activation: int) -> int:
        """Return the route selected by ``graph_fitting_energy_gradient(..., tile=0)``."""
        return int(
            torch.ops.deepmd.graph_fitting_route_rule(
                self.weights, run_nodes, activation
            )
        )

    def _uses_fused_route(self, run_nodes: int) -> bool:
        """Return whether ``graph_fitting_energy_gradient`` takes the fused kernel."""
        return all(self._route_rule(run_nodes, act) != PER_LAYER for act in (0, 1))

    def _require_fused_route(self, run_nodes: int, activation: int = 1) -> int:
        """Assert that ``graph_fitting_energy_gradient`` selects a fused shape key."""
        route = self._route_rule(run_nodes, activation)
        self.assertGreater(
            route,
            0,
            f"expected a positive fused route key for {run_nodes} nodes, got {route}",
        )
        return route

    def _fused_repetitions(self, base_nodes):
        """Return a repetition count whose run size uses the fused kernel, or None.

        Prefers ``1`` when the device routes ``base_nodes`` directly to a fused
        cluster or latency shape, and otherwise checks larger repetitions up to
        the throughput regime (more than one 32-node panel per SM).
        """
        if self._uses_fused_route(base_nodes):
            return 1
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        throughput_rep = (32 * sms) // base_nodes + 1
        for rep in (2, 4, 8, 16, throughput_rep):
            if self._uses_fused_route(base_nodes * rep):
                return rep
        return None

    def _skip_without_fused_route(self):
        self.skipTest(
            "graph_fitting_route_rule does not select the fused kernel for "
            "this network on this device and build"
        )

    def evaluate(self, x, types, activation=1):
        """Evaluate the separate per-layer forward and backward operators."""
        energy, saved = torch.ops.deepmd.graph_fitting(
            x,
            types,
            self.weights,
            self.biases,
            [1, 1, 1],
            self.head,
            self.head_bias,
            self.atomic_bias,
            activation,
        )
        gradient = torch.ops.deepmd.graph_fitting_backward(
            torch.ones_like(energy),
            saved,
            self.weights,
            self.biases,
            [1, 1, 1],
            self.head,
            activation,
        )
        return energy, gradient

    def evaluate_fused(
        self, x, types, activation=1, *, in_place=False, check_route=True
    ):
        """Evaluate the in-place energy/gradient route and verify it uses the fused kernel."""
        if check_route:
            self._require_fused_route(x.shape[0], activation)
        gradient = x if in_place else x.clone()
        energy = torch.ops.deepmd.graph_fitting_energy_gradient(
            gradient,
            types,
            self.weights,
            self.biases,
            [1, 1, 1],
            self.head,
            self.head_bias,
            self.atomic_bias,
            activation,
            torch.ones((x.shape[0], 1), device=x.device, dtype=torch.float64),
            0,
        )
        return energy, gradient

    def _check_batch_rows_and_backward(self, evaluate, repetitions_list):
        for activation in (0, 1):
            single = self.evaluate(self.x, self.types, activation)
            for repetitions in repetitions_list:
                with self.subTest(
                    operator=evaluate.__name__,
                    activation=activation,
                    repetitions=repetitions,
                ):
                    x = self.x.repeat(repetitions, 1)
                    types = self.types.repeat(repetitions)
                    full = evaluate(x, types, activation)
                    for expected, actual in zip(single, full, strict=True):
                        # Check every repeated block, including the final
                        # partial GEMM tile, not only the leading rows.
                        torch.testing.assert_close(
                            actual.reshape(repetitions, *expected.shape),
                            expected.unsqueeze(0).expand(repetitions, *expected.shape),
                            atol=0,
                            rtol=0,
                        )

    def test_batch_rows_and_backward_are_identical(self):
        self._check_batch_rows_and_backward(self.evaluate, (2, 4, 8, 16))

    def test_fused_batch_rows_and_backward_are_identical(self):
        repetitions = [
            rep
            for rep in (1, 2, 4, 8, 16)
            if self._uses_fused_route(self.x.shape[0] * rep)
        ]
        if not repetitions:
            rep = self._fused_repetitions(self.x.shape[0])
            if rep is None:
                self._skip_without_fused_route()
            repetitions = [rep, 2 * rep]
        self._check_batch_rows_and_backward(self.evaluate_fused, repetitions)

    def _check_independent_streams_and_host_threads(self, evaluate, x, types):
        cases = (x, x * -0.5 + 0.03)
        expected = [self.evaluate(features, types) for features in cases]
        torch.cuda.synchronize(self.device)

        def worker(
            barrier: Barrier, features: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            try:
                stream = torch.cuda.Stream(device=self.device)
                with torch.cuda.stream(stream):
                    barrier.wait()
                    outputs = evaluate(features, types)
                stream.synchronize()
                return outputs
            except BaseException:
                # Release the other worker if setup fails before the wait.
                barrier.abort()
                raise

        outputs = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(2):
                # Each wave must occupy two host threads, even if one
                # submission would otherwise finish before the next starts.
                barrier = Barrier(2, timeout=30)
                futures = [pool.submit(worker, barrier, features) for features in cases]
                outputs.append([future.result() for future in futures])
        for wave in outputs:
            torch.testing.assert_close(wave, expected, atol=0, rtol=0)

    def test_independent_streams_and_host_threads(self):
        self._check_independent_streams_and_host_threads(
            self.evaluate, self.x, self.types
        )

    def test_fused_independent_streams_and_host_threads(self):
        rep = self._fused_repetitions(self.x.shape[0])
        if rep is None:
            self._skip_without_fused_route()
        x = self.x if rep == 1 else self.x.repeat(rep, 1)
        types = self.types if rep == 1 else self.types.repeat(rep)
        # Verify the fused route and warm static device queries before the
        # concurrent waves so the worker launches avoid host mutex contention.
        self._require_fused_route(x.shape[0])
        self._check_independent_streams_and_host_threads(
            lambda inp, atype: self.evaluate_fused(inp, atype, check_route=False),
            x,
            types,
        )

    def _check_concurrent_streams_on_one_host_thread(self, evaluate, cases):
        # Distinct inputs expose accidental sharing of intermediate storage.
        # Warm both streams before the concurrent submissions so first-use
        # initialization cannot serialize the work being checked.
        expected = [self.evaluate(x, types) for x, types in cases]
        torch.cuda.synchronize(self.device)
        streams = [torch.cuda.Stream(device=self.device) for _ in cases]
        for stream, (x, types) in zip(streams, cases, strict=True):
            with torch.cuda.stream(stream):
                evaluate(x, types)
        for stream in streams:
            stream.synchronize()

        outputs = []
        for _ in range(3):
            for stream, (x, types), reference in zip(
                streams, cases, expected, strict=True
            ):
                with torch.cuda.stream(stream):
                    outputs.append((reference, evaluate(x, types)))
        for stream in streams:
            stream.synchronize()
        for reference, output in outputs:
            for expected_value, value in zip(reference, output, strict=True):
                torch.testing.assert_close(expected_value, value, atol=0, rtol=0)

    def test_concurrent_streams_on_one_host_thread(self):
        cases = [
            (self.x.repeat(4, 1), self.types.repeat(4)),
            ((self.x * -0.5 + 0.03).repeat(3, 1), self.types.repeat(3)),
        ]
        self._check_concurrent_streams_on_one_host_thread(self.evaluate, cases)

    def test_fused_concurrent_streams_on_one_host_thread(self):
        scale = self._fused_repetitions(3 * self.x.shape[0])
        if scale is None:
            self._skip_without_fused_route()
        cases = [
            (self.x.repeat(4 * scale, 1), self.types.repeat(4 * scale)),
            (
                (self.x * -0.5 + 0.03).repeat(3 * scale, 1),
                self.types.repeat(3 * scale),
            ),
        ]
        for x, _ in cases:
            if not self._uses_fused_route(x.shape[0]):
                self._skip_without_fused_route()
            self._require_fused_route(x.shape[0])
        self._check_concurrent_streams_on_one_host_thread(
            lambda inp, atype: self.evaluate_fused(inp, atype, check_route=False),
            cases,
        )

    def _shifted_view(self, features: torch.Tensor) -> torch.Tensor:
        """Offset contiguous float32 features by one element from the allocation."""
        backing = features.new_empty(features.numel() + 1)
        shifted = backing[1:].view_as(features).copy_(features)
        self.assertEqual(shifted.data_ptr() % 16, 4)
        return shifted

    def test_minimum_aligned_feature_slice(self) -> None:
        shifted = self._shifted_view(self.x)
        for expected, actual in zip(
            self.evaluate(self.x, self.types),
            self.evaluate(shifted, self.types),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_fused_minimum_aligned_feature_slice(self):
        # Pass the 4-byte-aligned view in place so the fused kernel exercises
        # its unaligned input/output pointer branch rather than a cloned copy.
        rep = self._fused_repetitions(self.x.shape[0])
        if rep is None:
            self._skip_without_fused_route()
        base_x = self.x if rep == 1 else self.x.repeat(rep, 1)
        base_types = self.types if rep == 1 else self.types.repeat(rep)
        expected = self.evaluate_fused(base_x, base_types)
        shifted = self._shifted_view(base_x)
        actual = self.evaluate_fused(shifted, base_types, in_place=True)
        for expected_value, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, expected_value, atol=0, rtol=0)

    def _double_precision_reference(self, x, types, activation):
        # Independent autograd reference: do not obtain it from the candidate's
        # own backward implementation or weaken tolerances to hide a mismatch.
        act_fn = torch.tanh if activation == 0 else torch.nn.functional.silu
        x_ref = x.double().requires_grad_(True)
        current = x_ref
        for weight, bias in zip(self.weights, self.biases, strict=True):
            value = act_fn(current @ weight.double() + bias.double())
            if current.shape[1] == value.shape[1]:
                value = value + current
            current = value
        energy = (
            current @ self.head.double()
            + self.head_bias.double()
            + self.atomic_bias[types]
        )
        (gradient,) = torch.autograd.grad(energy.sum(), x_ref)
        return energy, gradient

    def _check_double_precision(self, evaluate: Callable, repetitions: int) -> None:
        x, types = self.x[:19], self.types[:19]
        inputs = x.repeat(repetitions, 1), types.repeat(repetitions)
        for activation in (0, 1):
            with self.subTest(activation=activation):
                expected = self._double_precision_reference(x, types, activation)
                actual = evaluate(*inputs, activation)
                for value, reference in zip(actual, expected, strict=True):
                    torch.testing.assert_close(
                        value.double().reshape(repetitions, *reference.shape),
                        reference.expand(repetitions, *reference.shape),
                        atol=1e-6,
                        rtol=1e-6,
                    )

    def test_independent_double_precision_reference(self) -> None:
        self._check_double_precision(self.evaluate, 1)

    def test_fused_independent_double_precision_reference(self) -> None:
        rep = self._fused_repetitions(19)
        if rep is None:
            self._skip_without_fused_route()
        self._check_double_precision(self.evaluate_fused, rep)

    def test_swiglu_route_bands(self) -> None:
        """Each sampled band has one rule among the routes its input admits."""
        device = self.device.index
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        width = 256
        largest = 64 * sms
        for din, routes in ((144, [1, 2, 32, 64]), (143, [1, 2, 4])):
            with self.subTest(din=din):
                weights = [self.x.new_empty((size, 2 * width)) for size in (din, width)]
                bounds = torch.ops.deepmd.graph_fitting_route_bands(
                    device, width, din, largest, SWIGLU
                )
                self.assertLessEqual(bounds[-1], largest)
                low = 1
                observed: list[int] = []
                for high in bounds:
                    self.assertLessEqual(low, high)
                    rule = torch.ops.deepmd.graph_fitting_route_rule(
                        weights, high, SWIGLU
                    )
                    self.assertEqual(
                        rule,
                        torch.ops.deepmd.graph_fitting_route_rule(weights, low, SWIGLU),
                    )
                    choices = torch.ops.deepmd.graph_fitting_route_choices(
                        device, weights, high, SWIGLU
                    )
                    self.assertIn(rule, choices)
                    if din % 4:
                        self.assertEqual(choices, routes)
                    if not observed or observed[-1] != rule:
                        observed.append(rule)
                    low = high + 1
                self.assertEqual(observed, routes)

    def test_swiglu_energy_and_seeded_gradient(self) -> None:
        """Every SwiGLU schedule preserves the seeded gradient across a short tail."""
        generator = torch.Generator(device=self.device).manual_seed(109)
        # A 65-node run contains a full tile and a partial tile of either
        # height. The last two nodes exercise reuse of the same workspace.
        tile = 65
        x = self.x[: tile + 2]
        types = self.types[: tile + 2]
        seed = torch.linspace(-1, 1, len(x), device=self.device, dtype=torch.float64)
        fingerprint = torch.ops.deepmd.graph_fitting_route_fingerprint(
            self.device.index
        )
        bias = self.atomic_bias - 41040.123456789
        for width in (256, 384, 512, 768, 1024):
            with self.subTest(width=width):
                weights = [
                    torch.randn(
                        size, 2 * width, device=self.device, generator=generator
                    )
                    / size**0.5
                    for size in (x.shape[1], width)
                ]
                biases = [
                    torch.randn(2 * width, device=self.device, generator=generator)
                    * 0.1
                    for _ in weights
                ]
                head = (
                    torch.randn(width, device=self.device, generator=generator)
                    / width**0.5
                )
                ref = x.double().requires_grad_(True)
                hidden = ref
                for w, b in zip(weights, biases, strict=True):
                    value, gate = (hidden @ w.double() + b.double()).chunk(2, dim=1)
                    hidden = value * torch.nn.functional.silu(gate)
                expected = hidden @ head.double() + bias[types]
                (grad,) = torch.autograd.grad(expected, ref, seed)
                args = (
                    types,
                    weights,
                    biases,
                    [0, 0],
                    head,
                    head.new_empty(0),
                    bias,
                    SWIGLU,
                )
                energy, saved = torch.ops.deepmd.graph_fitting(x, *args)
                separate = torch.ops.deepmd.graph_fitting_backward(
                    seed, saved, weights, biases, [0, 0], head, SWIGLU
                )
                dx = x.clone()
                joint = torch.ops.deepmd.graph_fitting_energy_gradient(
                    dx, *args, seed, 5
                )
                torch.testing.assert_close(
                    energy.flatten(), expected, atol=1e-6, rtol=0
                )
                torch.testing.assert_close(
                    separate.double(), grad, atol=1e-6, rtol=1e-6
                )
                torch.testing.assert_close(joint, energy, atol=0, rtol=0)
                torch.testing.assert_close(dx, separate, atol=0, rtol=0)

                packed = torch.cat([w.mT.flatten() for w in weights])
                choices = torch.ops.deepmd.graph_fitting_route_choices(
                    self.device.index, weights, tile, SWIGLU
                )
                self.assertCountEqual(choices, [1, 2, 4, 32, 64])
                for rows in choices:
                    with self.subTest(rows=rows):
                        table = [ROUTE_TABLE_MAGIC, *fingerprint, 1, rows]
                        self.assertEqual(
                            torch.ops.deepmd.graph_fitting_route_resolve(
                                weights, tile, table, SWIGLU
                            ),
                            rows,
                        )
                        dx = x.clone()
                        joint = torch.ops.deepmd.graph_fitting_energy_gradient.routed(
                            dx, *args, seed, tile, packed, table
                        )
                        torch.testing.assert_close(joint, energy, atol=0, rtol=0)
                        torch.testing.assert_close(dx, separate, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
