# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare activation values and first derivatives across array namespaces."""

import math

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.config.arguments.common import (
    VALID_ACTIVATION,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.nn.network import (
    NativeLayer,
    get_activation_fn,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)
from deepmd.execution.layers.network import (
    _torch_activation,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ...support.serialization import (
    INSTALLED_ARRAY_API_STRICT,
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
    if INSTALLED_ARRAY_API_STRICT:
        import array_api_strict as xp

        result = reference(xp.asarray(probe))
        np.testing.assert_allclose(expected, to_numpy_array(result), atol=1e-10)

    x = torch.tensor(probe, device=DEVICE, requires_grad=True)
    output = _torch_activation(x, name)
    np.testing.assert_allclose(expected, to_numpy_array(output), atol=1e-10)
    (gradient,) = torch.autograd.grad(output.sum(), x)
    eps = 1e-6
    numeric = (reference(probe + eps) - reference(probe - eps)) / (2 * eps)
    np.testing.assert_allclose(to_numpy_array(gradient), numeric, rtol=1e-5, atol=1e-6)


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
    y = _torch_activation(x, name)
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
            return _torch_activation(x, "silut:10.0")

    model = Silut()
    x = torch.tensor([-1.0, 10.0, 15.0], dtype=torch.float64)
    traced = make_fx(model)(x)
    exported = torch.export.export(model, (x,)).module()
    probe = x.flip(0)
    expected = model(probe)
    for program in (traced, exported):
        torch.testing.assert_close(program(probe), expected, rtol=1e-12, atol=1e-12)
