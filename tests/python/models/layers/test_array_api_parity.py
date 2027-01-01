# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from unittest.mock import (
    patch,
)

import array_api_compat
import numpy as np
import pytest

from deepmd.dpmodel.array_api import (
    _xp_einsum_fallback,
    to_numpy_array,
    xp_add_at,
    xp_asarray_nodetach,
    xp_einsum,
    xp_maximum_at,
    xp_scatter_sum,
    xp_sigmoid,
    xp_uniform,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)

from ...support.serialization import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    import torch

    from deepmd.execution.runtime.env import (
        DEVICE,
    )

if INSTALLED_ARRAY_API_STRICT:
    import array_api_strict as xp


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestArrayConversion(unittest.TestCase):
    def test_torch_parameter_requires_grad(self) -> None:
        param = torch.nn.Parameter(
            torch.tensor([1.0, 2.0], dtype=torch.float64, device=DEVICE)
        )
        self.assertTrue(param.requires_grad)
        np.testing.assert_allclose(
            to_numpy_array(param), np.array([1.0, 2.0], dtype=np.float64)
        )
        self.assertTrue(param.requires_grad)
        self.assertEqual(param.device, DEVICE)

    def test_foreign_tensor_is_converted_to_numpy_namespace(self) -> None:
        tensor = torch.tensor([1.0, 2.0], dtype=torch.float64, device=DEVICE)
        numpy_namespace = array_api_compat.array_namespace(np.empty(0))

        # A CUDA tensor rejects the direct NumPy protocol. Simulate that
        # boundary on CPU so the device-to-host fallback is exercised on every
        # platform.
        with patch.object(
            torch.Tensor,
            "numpy",
            side_effect=TypeError("direct conversion is unavailable"),
        ):
            converted = xp_asarray_nodetach(numpy_namespace, tensor)

        self.assertIsInstance(converted, np.ndarray)
        np.testing.assert_allclose(converted, np.array([1.0, 2.0]))

    def test_native_tensor_keeps_its_autograd_graph(self) -> None:
        """Native conversions preserve the source parameter's gradient path."""
        tensor = torch.nn.Parameter(
            torch.tensor([1.0, 2.0], dtype=torch.float64, device=DEVICE)
        )
        namespace = array_api_compat.array_namespace(tensor)
        assert xp_asarray_nodetach(namespace, tensor) is tensor
        assert xp_asarray_nodetach(namespace, tensor, device=tensor.device) is tensor
        if tensor.is_cuda:
            converted = xp_asarray_nodetach(
                namespace, tensor, device=torch.device("cpu")
            )
            assert converted.device.type == "cpu"
        else:
            moved = xp_asarray_nodetach(namespace, tensor, device=torch.device("meta"))
            assert moved.device.type == "meta"
            assert moved.requires_grad
            converted = xp_asarray_nodetach(namespace, tensor, dtype=torch.float32)
            assert converted.dtype == torch.float32
        (grad,) = torch.autograd.grad(converted.square().sum(), tensor)
        torch.testing.assert_close(grad, 2 * tensor)


_ARRAYS = [pytest.param(np.asarray, id="numpy")]
if INSTALLED_TORCH:
    _ARRAYS.append(pytest.param(torch.from_numpy, id="torch"))
if INSTALLED_ARRAY_API_STRICT:
    _ARRAYS.append(pytest.param(xp.asarray, id="strict"))


@pytest.fixture(params=_ARRAYS)
def asarray(request: pytest.FixtureRequest) -> Callable:
    """Convert NumPy test inputs to the array namespace under test."""
    return request.param


def test_vector_norm_default_axis(asarray: Callable) -> None:
    x = asarray(np.array([[3.0, 4.0]]))
    np.testing.assert_array_equal(to_numpy_array(safe_for_vector_norm(x)), 5.0)


def test_maximum_at(asarray: Callable) -> None:
    """Empty segments and segments containing only negative infinity remain neutral."""
    initial = asarray(np.full(3, -np.inf))
    indices = asarray(np.array([0, 0, 2, 2, 2], dtype=np.int64))
    values = asarray(np.array([-np.inf, -np.inf, -3.0, -2.0, -4.0]))
    result = xp_maximum_at(initial, indices, values)
    np.testing.assert_array_equal(to_numpy_array(result), [-np.inf, -np.inf, -2.0])


def test_scatter_sum(asarray: Callable) -> None:
    initial = asarray(np.ones((3, 2)))
    indices = asarray(np.array([[0, 1], [0, 2]]))
    values = asarray(np.array([[2.0, 3.0], [4.0, 5.0]]))
    result = xp_scatter_sum(initial, 0, indices, values)
    np.testing.assert_array_equal(to_numpy_array(result), [[7, 1], [1, 4], [1, 6]])
    if array_api_compat.is_torch_array(initial):
        np.testing.assert_array_equal(to_numpy_array(initial), 1.0)


def test_add_at(asarray: Callable) -> None:
    """Repeated indices accumulate every contribution."""
    initial = asarray(np.zeros((5, 3)))
    indices = asarray(np.array([0, 1, 1, 3]))
    result = xp_add_at(initial, indices, asarray(np.ones((4, 3))))
    expected = np.repeat([[1], [2], [0], [1], [0]], 3, axis=1)
    np.testing.assert_allclose(to_numpy_array(result), expected, atol=1e-10)
    if array_api_compat.is_torch_array(initial):
        np.testing.assert_array_equal(to_numpy_array(initial), 0.0)


def test_sigmoid(asarray: Callable) -> None:
    values = np.arange(-2.0, 3.0)
    result = xp_sigmoid(asarray(values))
    np.testing.assert_allclose(
        to_numpy_array(result), (np.tanh(0.5 * values) + 1.0) / 2, atol=1e-10
    )


def test_half_precision_sigmoid_tail() -> None:
    values = np.array([-12.0, 12.0], dtype=np.float16)
    expected = 1 / (1 + np.exp(-values.astype(np.float64)))
    np.testing.assert_array_equal(xp_sigmoid(values), expected.astype(np.float16))


class TestXpUniform(unittest.TestCase):
    """Each backend draws with its own generator, on the reference device."""

    @unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
    def test_torch_seed_replay(self) -> None:
        like = torch.zeros(7, dtype=torch.float64, device=DEVICE)
        with torch.random.fork_rng():
            torch.manual_seed(4321)
            a = xp_uniform(like, 512, 0.0, 2.0 * np.pi)
            torch.manual_seed(4321)
            b = xp_uniform(like, 512, 0.0, 2.0 * np.pi)
            torch.manual_seed(1234)
            c = xp_uniform(like, 512, 0.0, 2.0 * np.pi)

        assert a.shape == (512,)
        assert a.dtype == like.dtype
        assert a.device.type == like.device.type
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
        assert not torch.allclose(a, c)
        assert float(a.min()) >= 0.0
        assert float(a.max()) < 2.0 * np.pi

    def test_numpy_fallback_replays_under_the_project_seed(self) -> None:
        """The fallback uses deepmd's seeded generator, not a fresh one."""
        from deepmd import (
            sampling_rng,
        )

        like = np.zeros(3, dtype=np.float64)
        self.addCleanup(sampling_rng.set_state, sampling_rng.get_state())
        sampling_rng.seed(777)
        a = xp_uniform(like, 64, -1.0, 1.0)
        sampling_rng.seed(777)
        b = xp_uniform(like, 64, -1.0, 1.0)
        sampling_rng.seed(778)
        c = xp_uniform(like, 64, -1.0, 1.0)

        assert a.shape == (64,)
        assert a.dtype == like.dtype
        np.testing.assert_array_equal(a, b)
        assert not np.allclose(a, c)
        assert a.min() >= -1.0
        assert a.max() < 1.0


def _projection() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project each focus independently by matrix multiplication."""
    rng = np.random.default_rng(20260825)
    lhs = rng.normal(size=(7, 3, 5))
    rhs = rng.normal(size=(5, 3, 4))
    expected = np.stack([lhs[:, i] @ rhs[:, i] for i in range(3)], axis=1)
    return lhs, rhs, expected


def test_projection(asarray: Callable) -> None:
    lhs, rhs, expected = _projection()
    result = xp_einsum("bfi,ifo->bfo", asarray(lhs), asarray(rhs))
    np.testing.assert_allclose(to_numpy_array(result), expected, atol=1e-12)


class TestXpEinsumConsistent(unittest.TestCase):
    """The Array API fallback expresses the same contraction as a batched matmul."""

    def test_shared_axes_broadcast_independently(self) -> None:
        lhs = np.arange(3.0).reshape(1, 1, 3, 1)
        rhs = np.arange(3.0).reshape(3, 1, 1, 1)
        for labels in ("ndfi,difo->ndfo", "ndfi,difo->no"):
            result = _xp_einsum_fallback(labels, lhs, rhs)
            np.testing.assert_array_equal(result, np.einsum(labels, lhs, rhs))
            with self.assertRaisesRegex(ValueError, "Incompatible lengths"):
                _xp_einsum_fallback(
                    labels, np.ones((1, 2, 3, 1)), np.ones((3, 1, 2, 1))
                )

    def test_fallback_handles_the_plain_matmul(self) -> None:
        rng = np.random.default_rng(7)
        lhs, rhs = rng.normal(size=(6, 4)), rng.normal(size=(4, 9))
        result = _xp_einsum_fallback("ij,jk->ik", lhs, rhs)
        np.testing.assert_allclose(lhs @ rhs, to_numpy_array(result), atol=1e-12)

    def test_implicit_form_is_rejected(self) -> None:
        """An implicit output would be ambiguous to the fallback."""
        lhs, rhs, _ = _projection()
        with self.assertRaises(ValueError):
            xp_einsum("bfi,ifo", lhs, rhs)

    def test_fallback_reorders_the_output(self) -> None:
        """The output order is part of the specification, not of the operands."""
        lhs, rhs, expected = _projection()
        result = _xp_einsum_fallback("bfi,ifo->bof", lhs, rhs)
        np.testing.assert_allclose(expected.swapaxes(1, 2), result, atol=1e-12)

    def test_fallback_batches_over_several_labels(self) -> None:
        """Per-degree projections may share weights across the focus dimension."""
        rng = np.random.default_rng(31)
        lhs = rng.normal(size=(6, 4, 2, 5))  # (N, D, F, Cin)
        rhs = rng.normal(size=(4, 5, 2, 3))  # (D, Cin, F, Cout)
        for labels, weights in (
            ("ndfi,difo->ndfo", rhs),
            ("ndfi,dio->ndfo", rhs[:, :, 0]),
        ):
            actual = _xp_einsum_fallback(labels, lhs, weights)
            np.testing.assert_allclose(
                np.einsum(labels, lhs, weights), to_numpy_array(actual), atol=1e-12
            )

    def test_fallback_rejects_what_it_cannot_express(self) -> None:
        """The binary fallback cannot extract diagonals or reduce a single input."""
        lhs, rhs, _ = _projection()
        with self.assertRaisesRegex(ValueError, "vanishes"):
            _xp_einsum_fallback("abc,def->abf", lhs, rhs)
        square = np.eye(4)
        with self.assertRaisesRegex(ValueError, "diagonal"):
            _xp_einsum_fallback("ii,ij->ij", square, square)
        with self.assertRaisesRegex(ValueError, "binary"):
            _xp_einsum_fallback("ab,bc,cd->ad", square, square, square)
