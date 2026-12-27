# SPDX-License-Identifier: LGPL-3.0-or-later
"""GPU regressions for full-batch fitting energy and gradient invariance.

Exercises both the separate per-layer CUDA operators (``graph_fitting`` and
``graph_fitting_backward``) and the fused energy/gradient operator
(``graph_fitting_energy_gradient``). Fused cases explicitly query and assert
``graph_fitting_route_rule`` so they never pass via a silent per-layer fallback
when a device or build does not serve the fused kernel, while per-layer tests
continue to run unconditionally on any CUDA fitting build.

The optional ``DEEPMD_TEST_OP_LIBRARY`` environment variable supports testing
an isolated C++ build without replacing an installed Python environment.
"""

import importlib
import os
import unittest
from concurrent.futures import (
    ThreadPoolExecutor,
)
from threading import (
    Barrier,
)

import torch

if os.environ.get("DEEPMD_TEST_OP_LIBRARY"):
    torch.ops.load_library(os.environ["DEEPMD_TEST_OP_LIBRARY"])
else:
    importlib.import_module("deepmd.pt.cxx_op")

# Matches kFittingPerLayer in source/op/pt/graph_ops.h and
# deepmd.pt_expt.kernels.fitting_routes.PER_LAYER; kept local so isolated
# DEEPMD_TEST_OP_LIBRARY runs do not require importing deepmd.
_PER_LAYER_ROUTE = -1


def _has_fitting_cuda_kernels():
    """Require CUDA implementations, not just schemas from a CPU-only ops build."""
    return all(
        hasattr(torch.ops.deepmd, name)
        and torch._C._dispatch_has_kernel_for_dispatch_key(f"deepmd::{name}", "CUDA")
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

    def _route_rule(self, run_nodes):
        """Return the route selected by ``graph_fitting_energy_gradient(..., tile=0)``."""
        return int(torch.ops.deepmd.graph_fitting_route_rule(self.weights, run_nodes))

    def _uses_fused_route(self, run_nodes):
        """Return whether ``graph_fitting_energy_gradient`` takes the fused kernel."""
        return self._route_rule(run_nodes) != _PER_LAYER_ROUTE

    def _require_fused_route(self, run_nodes):
        """Assert that ``graph_fitting_energy_gradient`` selects a fused shape key."""
        route = self._route_rule(run_nodes)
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
            self._require_fused_route(x.shape[0])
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

    def _requested_bytes(self):
        return torch.cuda.memory_stats(self.device).get(
            "requested_bytes.all.allocated", 0
        )

    def test_single_cta_workspace(self):
        """A throughput run saves only the layers below the head."""
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        # More than one 32-row panel per SM selects the single-CTA
        # throughput shape when the device serves this width.
        rep = (32 * sms) // self.x.shape[0] + 1
        tile = rep * len(self.x)
        if not self._uses_fused_route(tile):
            self._skip_without_fused_route()

        if not self._requested_bytes():
            self.skipTest("the CUDA allocator does not report requested bytes")
        # A short tail can still require an exchange sheet when the full
        # tile needs none. It must fit, without reserving a full extra sheet.
        for layers, tail in ((1, 0), (len(self.weights), 0), (1, 17)):
            with self.subTest(layers=layers, tail=tail):
                x = self.x.repeat(rep + 1, 1)[: tile + tail]
                types = self.types.repeat(rep + 1)[: tile + tail]
                weights = self.weights[:layers]
                biases = self.biases[:layers]
                resnets = [1] * layers
                expected, saved = torch.ops.deepmd.graph_fitting(
                    x,
                    types,
                    weights,
                    biases,
                    resnets,
                    self.head,
                    self.head_bias,
                    self.atomic_bias,
                    1,
                )
                seed = torch.ones_like(expected)
                gradient = torch.ops.deepmd.graph_fitting_backward(
                    seed, saved, weights, biases, resnets, self.head, 1
                )
                actual = x.clone()
                before = self._requested_bytes()
                energy = torch.ops.deepmd.graph_fitting_energy_gradient(
                    actual,
                    types,
                    weights,
                    biases,
                    resnets,
                    self.head,
                    self.head_bias,
                    self.atomic_bias,
                    1,
                    seed,
                    tile if tail else 0,
                )
                allocated = self._requested_bytes() - before
                # These weights need no padding in the transpose. Count the
                # result, transposed weights and pre-activations, excluding
                # allocator rounding and any cached blocks.
                sheets = max(tile * (layers - 1), tail * layers) * self.head.nbytes
                self.assertLessEqual(
                    allocated, energy.nbytes + sum(w.nbytes for w in weights) + sheets
                )
                torch.testing.assert_close(energy, expected, atol=0, rtol=0)
                torch.testing.assert_close(actual, gradient, atol=0, rtol=0)

    def test_per_layer_workspace(self):
        """The final pre-activation can hold the second temporary slot."""
        # A width of 188 has no fused shape and needs a partial head group.
        # Three 64-column tiles take the large layout above 48 nodes per SM.
        width = self.head.numel() - 4
        head = self.head[:width]
        ws = [w[:width, :width].contiguous() for w in self.weights]
        bs = [b[:width] for b in self.biases]
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        tile = 48 * sms + 1
        nodes = tile + 17
        rep = (nodes - 1) // len(self.x) + 1
        x = self.x.repeat(rep, 1)[:nodes]
        types = self.types.repeat(rep)[:nodes]
        ops = torch.ops.deepmd
        for layers in (1, 2, 3, 4):
            with self.subTest(layers=layers):
                weights = (ws + ws[-1:])[:layers]
                biases = (bs + bs[-1:])[:layers]
                self.assertEqual(
                    ops.graph_fitting_route_rule(weights, tile), _PER_LAYER_ROUTE
                )
                args = (
                    types,
                    weights,
                    biases,
                    [1] * layers,
                    head,
                    self.head_bias,
                    self.atomic_bias,
                    1,
                )
                # One partial dot per 32 columns plus at most one full-width
                # activation. A separate backward must not modify saved.
                scratch = (width + 31) // 32 + (width if layers > 1 else 0)
                before = self._requested_bytes()
                energy, saved = ops.graph_fitting(x, *args)
                if before:
                    self.assertLessEqual(
                        self._requested_bytes() - before,
                        energy.nbytes
                        + saved.nbytes
                        + nodes * scratch * saved.element_size(),
                    )
                seed = torch.ones_like(energy)
                original = saved.clone()
                expected = ops.graph_fitting_backward(
                    seed, saved, weights, biases, [1] * layers, head, 1
                )
                torch.testing.assert_close(saved, original, atol=0, rtol=0)

                # This backward can reuse the final pre-activation after it
                # has been read. The shorter tail shares the same allocation.
                gradient = x.clone()
                before = self._requested_bytes()
                actual = ops.graph_fitting_energy_gradient(gradient, *args, seed, tile)
                if before:
                    self.assertLessEqual(
                        self._requested_bytes() - before,
                        actual.nbytes
                        + tile * (layers * width + scratch) * saved.element_size(),
                    )
                torch.testing.assert_close(actual, energy, atol=0, rtol=0)
                torch.testing.assert_close(gradient, expected, atol=0, rtol=0)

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
        self._check_batch_rows_and_backward(self.evaluate, (1, 2, 4, 8, 16))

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
        expected = self.evaluate(x, types)
        torch.cuda.synchronize(self.device)

        def worker(barrier):
            try:
                stream = torch.cuda.Stream(device=self.device)
                with torch.cuda.stream(stream):
                    barrier.wait()
                    outputs = evaluate(x, types)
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
                futures = [pool.submit(worker, barrier) for _ in range(2)]
                outputs.extend(future.result() for future in futures)
        for output in outputs:
            for reference, value in zip(expected, output, strict=True):
                torch.testing.assert_close(reference, value, atol=0, rtol=0)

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

    def test_minimum_aligned_feature_slice(self):
        # A contiguous view can start only four bytes into its allocation.
        # Pointer alignment must not change the result of the reduction.
        backing = torch.empty(
            self.x.numel() + 1, device=self.device, dtype=self.x.dtype
        )
        shifted = backing[1:].view_as(self.x)
        shifted.copy_(self.x)
        self.assertEqual(shifted.data_ptr() % 16, 4)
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
        backing = torch.empty(
            base_x.numel() + 1, device=self.device, dtype=base_x.dtype
        )
        shifted = backing[1:].view_as(base_x)
        shifted.copy_(base_x)
        self.assertEqual(shifted.data_ptr() % 16, 4)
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

    def test_independent_double_precision_reference(self):
        x_base = self.x[:19]
        types_base = self.types[:19]
        for activation in (0, 1):
            with self.subTest(activation=activation):
                energy, gradient = self._double_precision_reference(
                    x_base, types_base, activation
                )
                actual_energy, actual_gradient = self.evaluate(
                    x_base, types_base, activation
                )
                torch.testing.assert_close(
                    actual_energy.flatten(), energy, atol=1e-6, rtol=1e-6
                )
                torch.testing.assert_close(
                    actual_gradient.double(), gradient, atol=1e-6, rtol=1e-6
                )

    def test_fused_independent_double_precision_reference(self):
        rep = self._fused_repetitions(19)
        if rep is None:
            self._skip_without_fused_route()
        x_base = self.x[:19]
        types_base = self.types[:19]
        x_fused = x_base if rep == 1 else x_base.repeat(rep, 1)
        types_fused = types_base if rep == 1 else types_base.repeat(rep)
        for activation in (0, 1):
            with self.subTest(activation=activation):
                energy, gradient = self._double_precision_reference(
                    x_base, types_base, activation
                )
                actual_energy, actual_gradient = self.evaluate_fused(
                    x_fused, types_fused, activation
                )
                torch.testing.assert_close(
                    actual_energy.reshape(rep, *energy.shape),
                    energy.unsqueeze(0).expand(rep, *energy.shape),
                    atol=1e-6,
                    rtol=1e-6,
                )
                torch.testing.assert_close(
                    actual_gradient.double().reshape(rep, *gradient.shape),
                    gradient.unsqueeze(0).expand(rep, *gradient.shape),
                    atol=1e-6,
                    rtol=1e-6,
                )


if __name__ == "__main__":
    unittest.main()
