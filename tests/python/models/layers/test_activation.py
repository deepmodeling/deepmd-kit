# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare activation values and derivatives across array namespaces."""

import math

import array_api_strict
import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.nn.layers.activation import (
    VALID_ACTIVATION,
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.device import (
    default_device,
)


@pytest.mark.parametrize(
    "name",
    [name.capitalize() for name in sorted(VALID_ACTIVATION)]
    + ["silut:10.0", "custom_silu:5.0"],
)
def test_activation(name: str) -> None:
    """Sample both sides of the SiLU transition away from the ReLU kinks."""
    probe = np.arange(-15.875, 16, 0.25).reshape(8, 16)
    reference = get_activation_fn(name)
    expected = reference(probe)
    for precision in ("float16", "bfloat16"):
        low = probe.astype(PRECISION_DICT[precision])
        activated = reference(low)
        assert activated.dtype == low.dtype
        np.testing.assert_allclose(
            activated.astype(np.float64), expected, rtol=0.01, atol=0.01
        )
    result = reference(array_api_strict.asarray(probe))
    np.testing.assert_allclose(expected, to_numpy_array(result), atol=1e-10)

    x = torch.tensor(probe, device=default_device(), requires_grad=True)
    output = get_activation_fn(name)(x)
    np.testing.assert_allclose(expected, to_numpy_array(output), atol=1e-10)
    (gradient,) = torch.autograd.grad(output.sum(), x)
    eps = 1e-6
    numeric = (reference(probe + eps) - reference(probe - eps)) / (2 * eps)
    np.testing.assert_allclose(to_numpy_array(gradient), numeric, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gelu_curvature(dtype: torch.dtype) -> None:
    """Compare the tanh GELU force pullback with its logistic form."""
    x = torch.tensor(
        [-8, -3, -1, -0.5, -(2**-12), 0, 2**-12, 0.5, 1, 3, 8],
        device=default_device(),
        dtype=dtype,
        requires_grad=True,
    )
    upstream = torch.linspace(
        -0.75, 0.5, x.numel(), device=default_device(), dtype=dtype
    )
    direction = torch.linspace(
        0.25, -1, x.numel(), device=default_device(), dtype=dtype
    )

    def derivatives(y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        (gradient,) = torch.autograd.grad(y, x, upstream, create_graph=True)
        (curvature,) = torch.autograd.grad(gradient, x, direction)
        return y, gradient, curvature

    expected = x * torch.sigmoid(2 * math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))
    tol = 16 * torch.finfo(dtype).eps
    torch.testing.assert_close(
        derivatives(get_activation_fn("gelu")(x)),
        derivatives(expected),
        atol=tol,
        rtol=tol,
    )


@pytest.mark.parametrize(
    ("name", "threshold"),
    [("silut", 3.0), ("silut:10.0", 10.0), ("custom_silu:5.0", 5.0)],
)
def test_silut_transition(name: str, threshold: float) -> None:
    """The continuation joins SiLU with matching value and nonzero slope."""
    x = torch.tensor(
        [-5.0, 0.0, threshold - 0.1, threshold, threshold + 0.5, 20.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    sigmoid = 1.0 / (1.0 + math.exp(-threshold))
    value = threshold * sigmoid
    slope = sigmoid + value * (1.0 - sigmoid)
    expected = torch.where(
        x < threshold,
        x * torch.sigmoid(x),
        torch.tanh(slope * (x - threshold)) + value,
    )
    y = get_activation_fn(name)(x)
    torch.testing.assert_close(y, expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        get_activation_fn(name)(x.detach().numpy()),
        y.detach().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    (gradient,) = torch.autograd.grad(y.sum(), x)
    assert torch.isfinite(gradient).all() and (gradient != 0.0).all()
    torch.testing.assert_close(gradient[3], gradient.new_tensor(slope))


@pytest.mark.parametrize(
    "name", ["silut:", "silut:abc", "silut:nan", "custom_silu:inf"]
)
def test_invalid_silut_transition(name: str) -> None:
    with pytest.raises(ValueError, match="threshold"):
        NativeLayer(1, 1, activation_function=name)


def test_negative_silut_transition() -> None:
    """The sigmoid and slope underflow safely for a large negative threshold."""
    fn = get_activation_fn("custom_silu:-1000")
    np.testing.assert_array_equal(fn(np.array([-1.0, 0.0, 1.0])), 0.0)


def test_silut_tracing() -> None:
    """Both graph capture paths retain the value-dependent branch."""

    class Silut(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return get_activation_fn("silut:10.0")(x)

    model = Silut()
    x = torch.tensor([-1.0, 10.0, 15.0], dtype=torch.float64)
    traced = make_fx(model)(x)
    exported = torch.export.export(model, (x,)).module()
    probe = x.flip(0)
    expected = model(probe)
    for program in (traced, exported):
        torch.testing.assert_close(program(probe), expected, rtol=1e-12, atol=1e-12)
