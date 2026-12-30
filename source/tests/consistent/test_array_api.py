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
    xp_add_at,
    xp_asarray_nodetach,
    xp_bincount,
    xp_einsum,
    xp_maximum_at,
    xp_scatter_sum,
    xp_setitem_at,
    xp_sigmoid,
    xp_uniform,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)

from .common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
)

if INSTALLED_PT_EXPT:
    import torch

    from deepmd.pt_expt.runtime.env import (
        DEVICE,
    )

if INSTALLED_ARRAY_API_STRICT:
    import array_api_strict as xp


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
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
        tensor = torch.nn.Parameter(
            torch.tensor([1.0, 2.0], dtype=torch.float64, device=DEVICE)
        )
        torch_namespace = array_api_compat.array_namespace(tensor)

        converted = xp_asarray_nodetach(torch_namespace, tensor)

        self.assertIs(converted, tensor)
        self.assertTrue(converted.requires_grad)

    def test_native_tensor_moves_to_a_requested_device(self) -> None:
        """A requested device is honoured, and the move keeps the graph.

        Model buffers and inputs normally travel together, so this is a no-op.
        Tracing is the exception: a CPU export of a CUDA-resident model runs
        CPU inputs through a module whose buffers stayed on the device, and
        ignoring the request there surfaces as a fake-tensor device error far
        downstream of the constant that caused it.
        """
        tensor = torch.nn.Parameter(
            torch.tensor([1.0, 2.0], dtype=torch.float64, device=DEVICE)
        )
        torch_namespace = array_api_compat.array_namespace(tensor)

        same = xp_asarray_nodetach(
            torch_namespace, tensor, device=array_api_compat.device(tensor)
        )
        self.assertIs(same, tensor)

        other = torch.device("cpu" if DEVICE.type == "cuda" else "meta")
        moved = xp_asarray_nodetach(torch_namespace, tensor, device=other)
        self.assertEqual(moved.device.type, other.type)
        self.assertTrue(moved.requires_grad)


_ARRAYS = [pytest.param(np.asarray, id="numpy")]
if INSTALLED_PT_EXPT:
    _ARRAYS.append(pytest.param(torch.from_numpy, id="torch"))
if INSTALLED_ARRAY_API_STRICT:
    _ARRAYS.append(pytest.param(xp.asarray, id="strict"))


@pytest.fixture(params=_ARRAYS)
def asarray(request: pytest.FixtureRequest) -> Callable:
    """Convert NumPy test inputs to the array namespace under test."""
    return request.param


def test_maximum_at(asarray: Callable) -> None:
    """Empty segments and segments containing only negative infinity remain neutral."""
    initial = asarray(np.full(2, -np.inf))
    indices = asarray(np.array([0, 0], dtype=np.int64))
    values = asarray(np.full(2, -np.inf))
    result = xp_maximum_at(initial, indices, values)
    assert np.isneginf(to_numpy_array(result)).all()


def test_scatter_sum(asarray: Callable) -> None:
    initial = asarray(np.zeros((3, 5)))
    indices = np.array([[0, 1, 2, 0, 0]])
    result = xp_scatter_sum(initial, 0, asarray(indices), asarray(np.ones((1, 5))))
    expected = np.eye(3)[indices[0]].T
    np.testing.assert_allclose(to_numpy_array(result), expected, atol=1e-10)
    if array_api_compat.is_torch_array(initial):
        np.testing.assert_array_equal(to_numpy_array(initial), 0.0)


def test_add_at(asarray: Callable) -> None:
    """Repeated indices accumulate every contribution."""
    initial = asarray(np.zeros((5, 3)))
    indices = asarray(np.array([0, 1, 1, 3]))
    result = xp_add_at(initial, indices, asarray(np.ones((4, 3))))
    expected = np.repeat([[1], [2], [0], [1], [0]], 3, axis=1)
    np.testing.assert_allclose(to_numpy_array(result), expected, atol=1e-10)
    if array_api_compat.is_torch_array(initial):
        np.testing.assert_array_equal(to_numpy_array(initial), 0.0)


def test_bincount(asarray: Callable) -> None:
    values = asarray(np.array([0, 1, 1, 3, 2, 1, 7]))
    np.testing.assert_array_equal(
        to_numpy_array(xp_bincount(values)), [1, 3, 1, 1, 0, 0, 0, 1]
    )
    weights = asarray(np.arange(1, 8, dtype=float) / 10)
    np.testing.assert_allclose(
        to_numpy_array(xp_bincount(values, weights=weights)),
        [0.1, 1.1, 0.5, 0.4, 0.0, 0.0, 0.0, 0.7],
        atol=1e-10,
    )
    np.testing.assert_array_equal(
        to_numpy_array(xp_bincount(values[:4], minlength=10)),
        [1, 2, 0, 1, 0, 0, 0, 0, 0, 0],
    )


def test_sigmoid(asarray: Callable) -> None:
    values = np.arange(-2.0, 3.0)
    result = xp_sigmoid(asarray(values))
    np.testing.assert_allclose(
        to_numpy_array(result), (np.tanh(0.5 * values) + 1.0) / 2, atol=1e-10
    )


def test_setitem_at(asarray: Callable) -> None:
    initial = asarray(np.zeros((5, 3)))
    mask = asarray(np.array([True, False, True, False, True]))
    result = xp_setitem_at(initial, mask, asarray(np.ones((3, 3))))
    expected = np.repeat([[1], [0], [1], [0], [1]], 3, axis=1)
    np.testing.assert_allclose(to_numpy_array(result), expected, atol=1e-10)
    if array_api_compat.is_torch_array(initial):
        np.testing.assert_array_equal(to_numpy_array(initial), 0.0)


class TestXpUniform(unittest.TestCase):
    """Each backend draws with its own generator, on the reference device."""

    @unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
    def test_torch_seed_replay(self) -> None:
        like = torch.zeros(7, dtype=torch.float64, device=DEVICE)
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
        # anti-vacuity: a constant would satisfy the replay check alone
        assert not torch.allclose(a, c)
        assert float(a.min()) >= 0.0
        assert float(a.max()) < 2.0 * np.pi

    def test_numpy_fallback_replays_under_the_project_seed(self) -> None:
        """The fallback uses deepmd's seeded generator, not a fresh one."""
        from deepmd.utils import random as dp_random

        like = np.zeros(3, dtype=np.float64)
        dp_random.seed(777)
        a = xp_uniform(like, 64, -1.0, 1.0)
        dp_random.seed(777)
        b = xp_uniform(like, 64, -1.0, 1.0)
        dp_random.seed(778)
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

    def setUp(self) -> None:
        self.lhs_np, self.rhs_np, self.ref = _projection()

    def test_fallback_matches_the_native_contraction(self) -> None:
        """The fallback is the reference the non-native namespaces rely on."""
        result = _xp_einsum_fallback("bfi,ifo->bfo", self.lhs_np, self.rhs_np)
        np.testing.assert_allclose(self.ref, to_numpy_array(result), atol=1e-12)
        # Label names carry no meaning beyond their positions.
        renamed = _xp_einsum_fallback("efi,ifo->efo", self.lhs_np, self.rhs_np)
        np.testing.assert_allclose(self.ref, to_numpy_array(renamed), atol=1e-12)

    def test_fallback_handles_the_plain_matmul(self) -> None:
        rng = np.random.default_rng(7)
        lhs, rhs = rng.normal(size=(6, 4)), rng.normal(size=(4, 9))
        result = _xp_einsum_fallback("ij,jk->ik", lhs, rhs)
        np.testing.assert_allclose(lhs @ rhs, to_numpy_array(result), atol=1e-12)

    def test_implicit_form_is_rejected(self) -> None:
        """An implicit output would be ambiguous to the fallback."""
        with self.assertRaises(ValueError):
            xp_einsum("bfi,ifo", self.lhs_np, self.rhs_np)

    def test_fallback_reorders_the_output(self) -> None:
        """The output order is part of the specification, not of the operands."""
        result = _xp_einsum_fallback("bfi,ifo->bof", self.lhs_np, self.rhs_np)
        np.testing.assert_allclose(
            np.einsum("bfi,ifo->bof", self.lhs_np, self.rhs_np),
            to_numpy_array(result),
            atol=1e-12,
        )

    def test_fallback_batches_over_several_labels(self) -> None:
        """The per-degree, per-focus projection shares two batch labels."""
        rng = np.random.default_rng(31)
        lhs = rng.normal(size=(6, 4, 2, 5))  # (N, D, F, Cin)
        rhs = rng.normal(size=(4, 5, 2, 3))  # (D, Cin, F, Cout)
        result = _xp_einsum_fallback("ndfi,difo->ndfo", lhs, rhs)
        np.testing.assert_allclose(
            np.einsum("ndfi,difo->ndfo", lhs, rhs),
            to_numpy_array(result),
            atol=1e-12,
        )

    def test_fallback_rejects_what_it_cannot_express(self) -> None:
        """A contraction outside the implemented shape must not be approximated.

        A label dropped from the output would need a reduction, a repeated
        label a diagonal, and more than two operands a contraction path;
        none of the three occurs in this codebase.
        """
        for subscripts in ("abc,def->abf", "ab,bc,cd->ad"):
            with self.assertRaises(ValueError):
                _xp_einsum_fallback(subscripts, self.lhs_np, self.rhs_np)
        square = np.eye(4)
        with self.assertRaises(ValueError):
            _xp_einsum_fallback("ii,ij->ij", square, square)
