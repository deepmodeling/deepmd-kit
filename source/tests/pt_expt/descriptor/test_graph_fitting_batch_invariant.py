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
import sys
import unittest
from concurrent.futures import (
    ThreadPoolExecutor,
)
from threading import (
    Barrier,
)

import pytest
import torch

if os.environ.get("DEEPMD_TEST_OP_LIBRARY"):
    torch.ops.load_library(os.environ["DEEPMD_TEST_OP_LIBRARY"])
else:
    importlib.import_module("deepmd.pt_expt.runtime.cxx_op")

# The isolated operator test uses the C++ activation and route-table codes
# without importing the Python bindings.
_PER_LAYER_ROUTE = -1
_SWIGLU = 2
_ROUTE_TABLE_MAGIC = 0x52545431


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


def _reference(x, args, seed=None):
    """Evaluate the layer equations and seeded pullback independently in FP64."""
    types, weights, biases, skips, head, offset, atomic, act = args
    root = y = x.double().requires_grad_()
    for w, b, skip in zip(weights, biases, skips, strict=True):
        z = y @ w.double() + b
        if act == _SWIGLU:
            value, gate = z.chunk(2, dim=1)
            z = value * torch.nn.functional.silu(gate)
        else:
            z = torch.tanh(z) if act == 0 else torch.nn.functional.silu(z)
        y = z + y if skip and z.shape == y.shape else z
    energy = y @ head.double()
    if offset.numel():
        energy = energy + offset
    energy = energy + atomic[types]
    if seed is None:
        seed = torch.ones_like(energy)
    return energy, torch.autograd.grad(energy, root, seed)[0]


_CUDA_FITTING = torch.cuda.is_available() and _has_fitting_cuda_kernels()


@unittest.skipUnless(
    _CUDA_FITTING,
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

    def _arguments(self, types, activation):
        return (
            types,
            self.weights,
            self.biases,
            [1, 1, 1],
            self.head,
            self.head_bias,
            self.atomic_bias,
            activation,
        )

    def evaluate(self, x, types, activation=1):
        """Evaluate the separate per-layer forward and backward operators."""
        args = self._arguments(types, activation)
        energy, saved = torch.ops.deepmd.graph_fitting(x, *args)
        gradient = torch.ops.deepmd.graph_fitting_backward(
            torch.ones_like(energy), saved, *args[1:5], activation
        )
        return energy, gradient

    def evaluate_fused(
        self, x, types, activation=1, *, in_place=False, check_route=True
    ):
        """Verify the selected fused route before evaluating its in-place gradient."""
        if check_route:
            self._require_fused_route(x.shape[0])
        gradient = x if in_place else x.clone()
        seed = self.atomic_bias.new_ones(len(x), 1)
        energy = torch.ops.deepmd.graph_fitting_energy_gradient(
            gradient, *self._arguments(types, activation), seed, 0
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

    def test_independent_double_precision_reference(self):
        x_base = self.x[:19]
        types_base = self.types[:19]
        for activation in (0, 1):
            with self.subTest(activation=activation):
                energy, gradient = _reference(
                    x_base, self._arguments(types_base, activation)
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
                    device, width, din, largest, _SWIGLU
                )
                self.assertLessEqual(bounds[-1], largest)
                low = 1
                observed: list[int] = []
                for high in bounds:
                    self.assertLessEqual(low, high)
                    rule = torch.ops.deepmd.graph_fitting_route_rule(
                        weights, high, _SWIGLU
                    )
                    self.assertEqual(
                        rule,
                        torch.ops.deepmd.graph_fitting_route_rule(
                            weights, low, _SWIGLU
                        ),
                    )
                    choices = torch.ops.deepmd.graph_fitting_route_choices(
                        device, width, high, _SWIGLU, din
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
                layers = weights, biases, [0, 0], head
                args = types, *layers, head.new_empty(0), bias, _SWIGLU
                expected, grad = _reference(x, args, seed)
                energy, saved = torch.ops.deepmd.graph_fitting(x, *args)
                separate = torch.ops.deepmd.graph_fitting_backward(
                    seed, saved, *layers, _SWIGLU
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
                    self.device.index, width, tile, _SWIGLU, x.shape[1]
                )
                self.assertCountEqual(choices, [1, 2, 4, 32, 64])
                for rows in choices:
                    with self.subTest(rows=rows):
                        table = [_ROUTE_TABLE_MAGIC, *fingerprint, 1, rows]
                        self.assertEqual(
                            torch.ops.deepmd.graph_fitting_route_resolve(
                                weights, tile, table, _SWIGLU
                            ),
                            rows,
                        )
                        dx = x.clone()
                        joint = torch.ops.deepmd.graph_fitting_energy_gradient.routed(
                            dx, *args, seed, tile, packed, table
                        )
                        torch.testing.assert_close(joint, energy, atol=0, rtol=0)
                        torch.testing.assert_close(dx, separate, atol=0, rtol=0)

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
                energy, gradient = _reference(
                    x_base, self._arguments(types_base, activation)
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


@pytest.mark.skipif(
    not _CUDA_FITTING, reason="requires CUDA and the optional fitting CUDA kernels"
)
class TestSplitFitting:
    """Compare split fitting, FP32 recovery and the independent FP64 pullback."""

    def setup_method(self) -> None:
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.supported = torch.cuda.get_device_capability(self.device)[0] >= 7
        self.types = torch.arange(35, device=self.device, dtype=torch.int64) % 6
        self.atomic_bias = torch.arange(6, dtype=torch.float64, device=self.device)

    @pytest.mark.parametrize(
        ("activation", "width"),
        [(0, 384), (1, 96), (1, 256)]
        + [(_SWIGLU, w) for w in (40, 48, 96, 112, 128, 192, 384)],
    )
    @pytest.mark.parametrize("products", [0, 3, 6])
    def test_split_energy_and_seeded_gradient(
        self, activation: int, width: int, products: int
    ) -> None:
        """Two full runs and a one-row tail with an unaligned input width."""
        op = torch.ops.deepmd
        gen = torch.Generator(device=self.device).manual_seed(139)

        def draw(rows, cols):
            values = torch.randn(
                rows, cols, generator=gen, device=self.device, dtype=torch.float32
            )
            return values / rows**0.5

        x = draw(35, 117)
        seed = torch.linspace(-1, 1, len(x), device=self.device, dtype=torch.float64)
        gated = activation == _SWIGLU
        cols = width * (2 if gated else 1)
        weights = [draw(d, cols) for d in (117, width, width)]
        biases = [draw(1, cols).flatten() / 8 for _ in weights]
        skips = [0, 0, 0] if gated else [0, 1, 1]
        head = draw(width, 1).flatten()
        args = (
            self.types,
            weights,
            biases,
            skips,
            head,
            x.new_full((1,), 0.125),
            self.atomic_bias,
            activation,
        )
        pack = op.graph_fitting_prepare(weights, products, gated)
        assert bool(pack.numel()) == bool(products and self.supported)
        params = *args, seed[:, None], 17, products
        if products and not self.supported:
            with pytest.raises(RuntimeError, match="split products unavailable"):
                op.graph_fitting_energy_gradient(x.clone(), *params, pack)
            return
        expected, gradient = _reference(x, args, seed)
        dx = x.clone()
        energy = op.graph_fitting_energy_gradient(dx, *params, pack)
        torch.testing.assert_close(energy.flatten(), expected, atol=1e-6, rtol=2e-6)
        torch.testing.assert_close(dx.double(), gradient, atol=1e-6, rtol=2e-5)
        if products:
            strict = op.graph_fitting_energy_gradient(
                x.clone(), *args, seed[:, None], 17, 0
            )
            assert not torch.equal(energy, strict)
            # Rebuild a pack tagged with a different layout.
            other = torch.zeros_like(pack).reshape(-1, 1 if pack.size(1) != 1 else 4)
            rebuilt = x.clone()
            actual = op.graph_fitting_energy_gradient(rebuilt, *params, other)
            assert torch.equal(actual, energy)
            assert torch.equal(rebuilt, dx)

    @pytest.mark.parametrize("width", [16, 384])
    @pytest.mark.parametrize("products", [3, 6])
    def test_split_descriptor_underflow(self, width: int, products: int) -> None:
        """Both panel and slab paths must retry a vanished input in FP32."""
        if not self.supported:
            pytest.skip("split products require CUDA SM70+")
        op = torch.ops.deepmd
        x = torch.zeros(3, width, device=self.device, dtype=torch.float32)
        x[0, 0], x[1, 0] = 2.0**-60, -(2.0**-60)
        weight = torch.eye(width, dtype=x.dtype, device=x.device)
        head = x.new_zeros(width)
        head[0] = 2.0**60
        bias = self.atomic_bias.new_zeros(6)
        args = (
            self.types[:3],
            [weight],
            [x.new_zeros(width)],
            [0],
            head,
            x.new_empty(0),
            bias,
            1,
        )
        expected, gradient = _reference(x, args)
        packed = op.graph_fitting_prepare([weight], products)
        dx = x.clone()
        energy = op.graph_fitting_energy_gradient(
            dx, *args, bias.new_ones(3, 1), 0, products, packed
        )
        torch.testing.assert_close(energy.flatten(), expected)
        torch.testing.assert_close(dx.double(), gradient)

    @pytest.mark.parametrize("products", [3, 6])
    def test_split_exception_replay(self, products: int) -> None:
        """An FP16 overflow in one row must not affect subsequent replays."""
        if not self.supported:
            pytest.skip("split products require CUDA SM70+")
        op = torch.ops.deepmd
        x = torch.zeros(35, 397, device=self.device, dtype=torch.float32)
        w = x.new_zeros(397, 384)
        w[-1, -1] = 2.0**-10
        head = x.new_zeros(384)
        head[-1] = 1
        empty = x.new_empty(0)
        bias = self.atomic_bias.new_zeros(6)
        args = self.types, [w], [empty], [0], head, empty, bias, 0
        seed = bias.new_ones(35, 1)
        packed = op.graph_fitting_prepare([w], products)
        dx = x.clone()
        replay = torch.cuda.CUDAGraph()
        with torch.cuda.graph(replay):
            dx.copy_(x)
            energy = op.graph_fitting_energy_gradient(
                dx, *args, seed, 17, products, packed
            )
        for value in (512.0, 0.125, -768.0, 0.0):
            x[::17, -1] = value
            replay.replay()
            expected = (x[:, -1:].double() * 2.0**-10).tanh()
            torch.testing.assert_close(energy, expected, atol=1e-7, rtol=1e-5)
            gradient = torch.zeros_like(dx)
            gradient[:, -1:] = (1 - expected.square()) * 2.0**-10
            torch.testing.assert_close(dx, gradient, atol=1e-8, rtol=1e-5)

    @pytest.mark.parametrize(
        "widths",
        [[13], [47, 31, 17], [7] * 9, [5] * 65, [1201, 1201]],
        ids=["13", "47-31-17", "7x9", "5x65", "1201x2"],
    )
    @pytest.mark.parametrize("products", [pytest.param(None, id="per-layer"), 0, 3, 6])
    def test_split_swiglu_general_layers(
        self, widths: list[int], products: int | None
    ) -> None:
        """A partial tile and changing widths must preserve the input pullback."""
        op = torch.ops.deepmd
        seed = self.atomic_bias[self.types] - 2
        gen = torch.Generator(device=self.device).manual_seed(20260917)
        x = (
            torch.randn(35, 19, device=self.device, dtype=torch.float32, generator=gen)
            * 0.2
        )
        weights, biases = [], []
        for din, width in zip([x.shape[1], *widths[:-1]], widths, strict=True):
            layer = x.new_zeros(din, 2 * width)
            layer[0, 0] = 1
            bias = x.new_zeros(2 * width)
            bias[width:] = 1.25
            weights.append(layer)
            biases.append(bias)
        params = weights, biases, [0] * len(widths), x.new_ones(widths[-1])
        args = self.types, *params, x.new_empty(0), self.atomic_bias, _SWIGLU
        if products is None:
            energy, state = op.graph_fitting(x, *args)
            pullback = op.graph_fitting_backward(seed, state, *params, _SWIGLU)
        else:
            pullback = x.clone()
            if products and (len(set(widths)) > 1 or not self.supported):
                with pytest.raises(RuntimeError, match="split products unavailable"):
                    op.graph_fitting_energy_gradient(
                        pullback, *args, seed, 17, products
                    )
                return
            energy = op.graph_fitting_energy_gradient(
                pullback, *args, seed, 17, products
            )
        expected, gradient = _reference(x, args, seed)
        torch.testing.assert_close(energy.flatten(), expected, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(pullback.double(), gradient, rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
