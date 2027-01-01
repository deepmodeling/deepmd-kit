# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scalar activation functions shared by model layers and compression."""

import math
from collections.abc import (
    Callable,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    is_half_precision,
)
from deepmd.tensors.array_api import (
    Array,
    xp_erf,
    xp_sigmoid,
)

VALID_ACTIVATION = (
    "gelu",
    "gelu_erf",
    "gelu_tf",
    "linear",
    "none",
    "relu",
    "relu6",
    "sigmoid",
    "silu",
    "silut",
    "softplus",
    "tanh",
)
ACTIVATION_PARAMETERS = (
    'Use "silut:<threshold>" to set the SiLU-to-tanh transition (default 3.0).'
)
GELU_SCALE = math.sqrt(2 / math.pi)
GELU_CUBIC = 0.044715


def canonical_activation(name: str) -> str:
    """Resolve the operation name while leaving SiLU parameters in the input."""
    name = name.lower()
    if name == "gelu_tf":
        return "gelu"
    if name == "none":
        return "linear"
    # Existing records also use custom_silu with an optional threshold.
    if name.partition(":")[0] in ("silut", "custom_silu"):
        return "silut"
    return name


def softplus_t(x: Array) -> Array:
    """Numerically stable softplus."""
    xp = array_api_compat.array_namespace(x)
    positive = x > 0
    exp_neg_abs = xp.exp(xp.where(positive, -x, x))
    tail = xp.log1p(exp_neg_abs)
    return xp.where(positive, x + tail, tail)


def silu_transition(name: str) -> tuple[float, float, float]:
    """Return the threshold, slope and value for a smooth SiLU-to-tanh join."""
    _, separator, value = name.partition(":")
    try:
        threshold = float(value) if separator else 3.0
    except ValueError as exc:
        raise ValueError(f"Expected a numeric SiLU threshold in {name!r}.") from exc
    if not math.isfinite(threshold):
        raise ValueError(f"Expected a finite SiLU threshold in {name!r}.")
    tail = math.exp(-abs(threshold))
    sigmoid = (1.0 if threshold >= 0 else tail) / (1.0 + tail)
    value = threshold * sigmoid
    return threshold, sigmoid + value * (1.0 - sigmoid), value


def _activation_precision(fn: Callable[[Array], Array]) -> Callable[[Array], Array]:
    """Promote low precision outside the native PyTorch activation kernels."""

    def apply(x: Array) -> Array:
        if array_api_compat.is_torch_array(x) or not is_half_precision(x.dtype):
            return fn(x)
        xp = array_api_compat.array_namespace(x)
        return xp.astype(fn(xp.astype(x, xp.float32)), x.dtype)

    return apply


def get_activation_fn(activation_function: str) -> Callable[[Array], Array]:
    """Resolve an activation function for Array API inputs."""
    name = canonical_activation(activation_function)
    if name == "tanh":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return xp.tanh(x)

        return fn
    elif name == "relu":

        def fn(x: Array) -> Array:
            if array_api_compat.is_torch_array(x):
                import torch

                return torch.relu(x)
            xp = array_api_compat.array_namespace(x)
            return x * xp.astype(x > 0, x.dtype)

        return fn
    elif name == "gelu":

        def fn(x: Array) -> Array:
            if array_api_compat.is_torch_array(x):
                import torch

                return torch.nn.functional.gelu(x, approximate="tanh")
            xp = array_api_compat.array_namespace(x)
            return 0.5 * x * (1 + xp.tanh(GELU_SCALE * (x + GELU_CUBIC * x**3)))

        return _activation_precision(fn)
    elif name == "gelu_erf":

        def fn(x: Array) -> Array:
            if array_api_compat.is_torch_array(x):
                import torch

                return torch.nn.functional.gelu(x)
            xp = array_api_compat.array_namespace(x)
            # Exact GELU, x * Phi(x). deepmd's "gelu"/"gelu_tf" are the tanh
            # approximation, which differs from this by up to 4.7e-4 per element.
            return 0.5 * x * (1 + xp_erf(x / xp.sqrt(xp.asarray(2.0, dtype=x.dtype))))

        return _activation_precision(fn)
    elif name == "relu6":

        def fn(x: Array) -> Array:
            if array_api_compat.is_torch_array(x):
                import torch

                return torch.clamp(x, min=0.0, max=6.0)
            xp = array_api_compat.array_namespace(x)
            return xp.where(
                x < 0, xp.full_like(x, 0), xp.where(x > 6, xp.full_like(x, 6), x)
            )

        return fn
    elif name == "softplus":

        def fn(x: Array) -> Array:
            if array_api_compat.is_torch_array(x):
                import torch

                return torch.nn.functional.softplus(x)
            return softplus_t(x)

        return fn
    elif name == "sigmoid":
        return xp_sigmoid
    elif name == "silu":

        def fn(x: Array) -> Array:
            if array_api_compat.is_torch_array(x):
                import torch

                return torch.nn.functional.silu(x)
            return x * xp_sigmoid(x)

        return fn
    elif name == "silut":
        threshold, slope, const = silu_transition(activation_function)

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return xp.where(
                x < threshold,
                x * xp_sigmoid(x),
                xp.tanh(slope * (x - threshold)) + const,
            )

        return _activation_precision(fn)
    elif name == "linear":

        def fn(x: Array) -> Array:
            return x

        return fn
    else:
        raise NotImplementedError(activation_function)
