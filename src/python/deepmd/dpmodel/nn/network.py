# SPDX-License-Identifier: LGPL-3.0-or-later
"""Array API neural network layers and portable model records."""

import itertools
import math
from collections.abc import (
    Callable,
    Sequence,
)
from typing import (
    Any,
    ClassVar,
)

import array_api_compat
import numpy as np

from deepmd.components import (
    check_version_compatibility,
)
from deepmd.dpmodel.array_api import (
    Array,
    NativeOP,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_erf,
    xp_sigmoid,
)
from deepmd.dpmodel.binding import (
    module_list,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.expert_linear import (
    ExpertContainer,
    ExpertWeights,
)
from deepmd.dpmodel.nn.experts import (
    expert_counts,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    is_half_precision,
    precision_name,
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


def resolve_swiglu_hidden_width(width: int, multiple: int = 8) -> int:
    r"""Round the parameter-matched SwiGLU width :math:`8d/3` up to a multiple.

    The hidden affine map produces twice this width for the value and gate.
    """
    if width <= 0:
        raise ValueError(f"`width` must be positive, got {width}")
    if multiple <= 0:
        raise ValueError(f"`multiple` must be positive, got {multiple}")
    numerator = 8 * int(width)
    denominator = 3 * int(multiple)
    return int(multiple) * ((numerator + denominator - 1) // denominator)


def layer_trainability(trainable: bool | list[bool], n_layers: int) -> list[bool]:
    """Resolve a training flag per layer, including any output projection."""
    if isinstance(trainable, bool):
        return [trainable] * n_layers
    if len(trainable) != n_layers:
        raise ValueError(
            f"Expected {n_layers} layer trainability flags, got {len(trainable)}."
        )
    return list(trainable)


def residual_copies(width_in: int, width_out: int) -> int:
    """Number of copies of the input in a width-compatible residual."""
    if width_out == width_in:
        return 1
    return 2 if width_out == 2 * width_in else 0


def softplus_t(x: Array) -> Array:
    """Numerically stable softplus."""
    xp = array_api_compat.array_namespace(x)
    positive = x > 0
    exp_neg_abs = xp.exp(xp.where(positive, -x, x))
    tail = xp.log1p(exp_neg_abs)
    return xp.where(positive, x + tail, tail)


def split_pair(pair: Any) -> tuple[Any, Any]:
    """Split equal channel groups with a single backward concatenation."""
    xp = array_api_compat.array_namespace(pair)
    shape = (*pair.shape[:-1], 2, pair.shape[-1] // 2)
    left, right = xp.unstack(xp.reshape(pair, shape), axis=-2)
    return left, right


class SwiGLU(NativeOP):
    """Point-wise SwiGLU on the last feature axis."""

    def call(self, inputs: Any) -> Any:
        # Split the 2H channels into equal gate and value groups.
        gate, value = split_pair(inputs)
        return gate * xp_sigmoid(gate) * value


class Identity(NativeOP):
    r"""Identity map :math:`y=x`."""

    def __init__(self) -> None:
        super().__init__()

    def call(self, x: Array) -> Array:
        """Return the input unchanged."""
        return x

    def serialize(self) -> dict:
        return {
            "@class": "Identity",
            "@version": 1,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Identity":
        return cls()


def _weight_shape(variables: dict[str, Any], rank: int) -> tuple[int, ...]:
    """Read the input and output dimensions from the stored weight."""
    weight = variables["w"]
    if weight is None or weight.ndim != rank:
        raise ValueError(
            f"Expected a rank-{rank} weight, got shape {np.shape(weight)}."
        )
    return tuple(weight.shape)


class WeightedLayer(NativeOP):
    """Bind trainable weights as parameters and frozen weights as buffers."""

    def __init__(self, trainable: bool, precision: str) -> None:
        self.trainable = trainable
        self.precision = precision

    def set_weight(self, name: str, value: Array | None) -> None:
        """Replace a weight with the layer's training and checkpoint policy."""
        if self.trainable:
            set_parameter(self, name, value)
        else:
            set_buffer(self, name, value)

    def dim_in(self) -> int:
        return self.w.shape[0]


class NativeLayer(WeightedLayer):
    r"""Native affine neural-network layer with optional residual connection.

    The activated branch is

    .. math::

       \mathbf z=\boldsymbol\phi(\mathbf x\mathbf W+\mathbf b),

    optionally scaled elementwise by a trainable timestep :math:`\mathbf d`.
    If ``resnet`` is enabled, the output is :math:`\mathbf z+\mathbf x` for
    equal widths, or :math:`\mathbf z+[\mathbf x,\mathbf x]` when the output
    width is twice the input width.

    Parameters
    ----------
    num_in : int
        Number of input features.
    num_out : int
        Number of output features.
    bias : bool, optional
        Whether to add a bias to the affine output.
    use_timestep : bool, optional
        Whether to scale the activated output for compatible residual widths.
    activation_function : str, optional
        The activation function of the layer.
    resnet : bool, optional
        Whether the layer is a residual layer.
    precision : str, optional
        The precision of the layer.
    seed : int, optional
        Random seed.
    trainable : bool, default=True
        Whether the layer is trainable.
    """

    expert_cls: ClassVar[type["ExpertLayer"]]

    def __init__(
        self,
        num_in: int,
        num_out: int,
        bias: bool = True,
        use_timestep: bool = False,
        activation_function: str | None = None,
        resnet: bool = False,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
        *,
        _variables: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(trainable, precision)
        self.activation_function = (
            activation_function if activation_function is not None else "none"
        )
        activation = canonical_activation(self.activation_function)
        if activation == "silut":
            silu_transition(self.activation_function)
        if activation not in VALID_ACTIVATION:
            raise ValueError(
                f"Unsupported activation function {self.activation_function!r}."
            )
        self.resnet = resnet
        prec = PRECISION_DICT[precision.lower()]
        if _variables is not None:
            # Expert increments bind after the plain weights define their shapes.
            NativeLayer._load_variables(self, _variables)
            return
        use_timestep = use_timestep and residual_copies(num_in, num_out) > 0
        rng = np.random.default_rng(seed)
        # Weights have variance 1 / (num_in + num_out), biases have unit
        # variance, and residual steps have mean 0.1 and standard deviation
        # 0.001. Near-zero residual steps slow convergence in fitting nets.
        weight = rng.normal(
            size=(num_in, num_out), scale=1.0 / np.sqrt(num_out + num_in)
        ).astype(prec)
        offset = rng.normal(size=(num_out,)).astype(prec) if bias else None
        timestep = (
            (rng.normal(size=(num_out,), scale=0.001) + 0.1).astype(prec)
            if use_timestep
            else None
        )
        self.set_weight("w", weight)
        self.set_weight("b", offset)
        self.set_weight("idt", timestep)
        self.check_shape_consistency()

    def serialize(self) -> dict:
        """Record the concrete precision and optional affine vectors."""
        data = {
            "w": to_numpy_array(self.w),
            "b": to_numpy_array(self.b),
            "idt": to_numpy_array(self.idt),
        }
        return {
            "@class": "Layer",
            "@version": 2,
            "bias": self.b is not None,
            "use_timestep": self.idt is not None,
            "activation_function": self.activation_function,
            "resnet": self.resnet,
            "precision": precision_name(self.precision),
            "trainable": self.trainable,
            "@variables": data,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NativeLayer":
        """Restore a matrix and flattened bias and timestep vectors."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 2, 1)
        data.pop("@class", None)
        variables = data.pop("@variables")
        layer = cls(*_weight_shape(variables, 2), _variables=variables, **data)
        for flag, name in (("bias", "b"), ("use_timestep", "idt")):
            if flag in data and data[flag] != (variables.get(name) is not None):
                raise ValueError(
                    f"Layer {flag}={data[flag]} conflicts with stored {name}."
                )
        return layer

    def _load_variables(self, variables: dict[str, Any]) -> None:
        self.set_weight("w", variables["w"])
        for name in ("b", "idt"):
            value = variables.get(name)
            self.set_weight(name, None if value is None else value.ravel())
        self.check_shape_consistency()

    def check_shape_consistency(self) -> None:
        """Each stored vector has one entry per output feature."""
        for name in ("b", "idt"):
            value = getattr(self, name)
            if value is not None and value.shape[0] != self.dim_out():
                raise ValueError(
                    f"Output width {self.dim_out()} does not match shape of {name} "
                    f"{tuple(value.shape)}."
                )

    def dim_out(self) -> int:
        return self.w.shape[1]

    def call(self, x: Array) -> Array:
        r"""Evaluate the affine, activation, timestep, and residual operations.

        In compact form, this returns
        :math:`\mathbf y=\mathbf r(\mathbf x)+
        \mathbf d\odot\boldsymbol\phi(\mathbf x\mathbf W+\mathbf b)`, where
        :math:`\mathbf r` is the configured identity/duplicated residual and
        :math:`\mathbf d=\mathbf 1` when no timestep is used.
        """
        if self.w is None or self.activation_function is None:
            raise ValueError(
                "The layer requires a weight matrix and an activation function."
            )
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        w = xp_asarray_nodetach(xp, self.w[...], device=device)
        y = xp.matmul(x, w)
        if self.b is not None:
            y = y + xp_asarray_nodetach(xp, self.b[...], device=device)
        return self._activate(x, y)

    def _activate(self, x: Array, y: Array, timestep: Array | None = None) -> Array:
        """Apply the activation, timestep, and residual to the affine output."""
        branch = self._activated_branch(x, y)
        if self.idt is not None:
            if timestep is None:
                timestep = xp_asarray_nodetach(
                    array_api_compat.array_namespace(x),
                    self.idt,
                    device=array_api_compat.device(x),
                )
            branch = branch * timestep
        return self.add_residual(x, branch)

    def add_residual(self, x: Array, y: Array) -> Array:
        """Add the identity or duplicated input to the scaled activated branch."""
        if not self.resnet:
            return y
        copies = residual_copies(*self.w.shape)
        if copies == 1:
            return y + x
        if copies == 2:
            xp = array_api_compat.array_namespace(x)
            return y + xp.concat([x, x], axis=-1)
        return y

    def _activated_branch(self, x: Array, y: Array) -> Array:
        xp = array_api_compat.array_namespace(x)
        if y.dtype != x.dtype:
            # NumPy matrix multiplication can promote bfloat16 inputs.
            y = xp.astype(y, x.dtype)
        return get_activation_fn(self.activation_function)(y)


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
    """Evaluate transcendental functions in at least FP32 and restore the input dtype."""

    def apply(x: Array) -> Array:
        if not is_half_precision(x.dtype):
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
            xp = array_api_compat.array_namespace(x)
            # https://stackoverflow.com/a/47936476/9567349
            return x * xp.astype(x > 0, x.dtype)

        return fn
    elif name == "gelu":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return 0.5 * x * (1 + xp.tanh(GELU_SCALE * (x + GELU_CUBIC * x**3)))

        return _activation_precision(fn)
    elif name == "gelu_erf":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            # Exact GELU, x * Phi(x). deepmd's "gelu"/"gelu_tf" are the tanh
            # approximation, which differs from this by up to 4.7e-4 per element.
            return 0.5 * x * (1 + xp_erf(x / xp.sqrt(xp.asarray(2.0, dtype=x.dtype))))

        return _activation_precision(fn)
    elif name == "relu6":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return xp.where(
                x < 0, xp.full_like(x, 0), xp.where(x > 6, xp.full_like(x, 6), x)
            )

        return fn
    elif name == "softplus":
        return softplus_t
    elif name == "sigmoid":
        return xp_sigmoid
    elif name == "silu":

        def fn(x: Array) -> Array:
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


class LayerNorm(WeightedLayer):
    r"""Implementation of layer normalization.

    For features normalized over the final axis, this layer computes

    .. math::

       \mathbf y=\boldsymbol\gamma\odot
       \frac{\mathbf x-\mu}{\sqrt{\sigma^2+\epsilon}}+\boldsymbol\beta,

    where :math:`\mu` and :math:`\sigma^2` are the mean and variance over
    that axis.

    Parameters
    ----------
    num_in : int
        The input dimension of the layer.
    eps : float, optional
        A small value added to prevent division by zero in calculations.
    uni_init : bool, optional
        Initialize the scale to one and the shift to zero.
    trainable : bool, optional
        Whether to optimize the scale and shift.
    precision : str, optional
        The precision of the layer.
    seed : int, optional
        Random seed.
    """

    def __init__(
        self,
        num_in: int,
        eps: float | None = 1e-5,
        uni_init: bool = True,
        trainable: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        *,
        _variables: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(trainable, precision)
        self.eps = 1e-5 if eps is None else eps
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError(f"LayerNorm requires a finite positive eps, got {eps}.")
        self.num_in = num_in
        prec = PRECISION_DICT[precision.lower()]
        if _variables is not None:
            self._load_variables(_variables)
            return
        if uni_init:
            weight = np.ones(num_in, dtype=prec)
            bias = np.zeros(num_in, dtype=prec)
        else:
            rng = np.random.default_rng(seed)
            weight = rng.normal(size=num_in, scale=1.0 / np.sqrt(num_in + 1)).astype(
                prec
            )
            bias = rng.normal(size=num_in).astype(prec)
        self.set_weight("w", weight)
        self.set_weight("b", bias)
        self.check_shape_consistency()

    def serialize(self) -> dict:
        """Record the scale, shift, and normalization epsilon."""
        data = {
            "w": to_numpy_array(self.w),
            "b": to_numpy_array(self.b),
        }
        return {
            "@class": "LayerNorm",
            "@version": 1,
            "eps": self.eps,
            "trainable": self.trainable,
            "precision": self.precision,
            "@variables": data,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "LayerNorm":
        """Restore the normalization width from the scale vector."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 1, 1)
        data.pop("@class", None)
        variables = data.pop("@variables")
        return cls(*_weight_shape(variables, 1), _variables=variables, **data)

    def _load_variables(self, variables: dict[str, Any]) -> None:
        self.set_weight("w", variables["w"])
        self.set_weight("b", variables["b"])
        self.check_shape_consistency()

    def check_shape_consistency(self) -> None:
        """Scale and shift use the same feature axis."""
        if self.b is None:
            raise ValueError("Layer normalization requires a shift vector.")
        if self.b.shape != self.w.shape:
            raise ValueError(
                f"Scale shape {tuple(self.w.shape)} does not match shape of b "
                f"{tuple(self.b.shape)}."
            )

    def dim_out(self) -> int:
        return self.w.shape[0]

    def call(self, x: Array) -> Array:
        """Normalize half-precision features in FP32 and round after the affine map."""
        xp = array_api_compat.array_namespace(x)
        dtype = x.dtype
        promote = is_half_precision(dtype)
        if promote:
            x = xp.astype(x, xp.float32)
        # An empty batch has no moments to compute. Keep the affine map
        # connected so that its parameters receive empty sums as gradients.
        if any(isinstance(d, int) and d == 0 for d in x.shape[:-1]):
            x_normalized = x
        else:
            mean = xp.mean(x, axis=-1, keepdims=True)
            var = xp.var(x, axis=-1, keepdims=True)
            x_normalized = (x - mean) / xp.sqrt(var + self.eps)
        result = x_normalized * self.w + self.b
        return xp.astype(result, dtype) if promote else result


class NativeNet(NativeOP):
    """Ordered layers initialized from modules or portable layer records."""

    layer_cls = NativeLayer

    def __init__(self, layers: Sequence[NativeLayer | dict] | None = None) -> None:
        super().__init__()
        self.layers = module_list(
            self,
            [
                self.layer_cls.deserialize(layer) if isinstance(layer, dict) else layer
                for layer in layers or ()
            ],
        )
        self.check_shape_consistency()

    def serialize(self) -> dict:
        """Record the layers in execution order."""
        return {
            "@class": "NN",
            "@version": 1,
            "layers": [layer.serialize() for layer in self.layers],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NativeNet":
        """Bind recorded layers using the concrete network class."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 1, 1)
        data.pop("@class", None)
        return cls(data["layers"])

    def __getitem__(self, key: int) -> Any:
        assert isinstance(key, int)
        return self.layers[key]

    def __setitem__(self, key: int, value: Any) -> None:
        assert isinstance(key, int)
        self.layers[key] = value

    def check_shape_consistency(self) -> None:
        for ii in range(len(self.layers) - 1):
            width = self.layers[ii].dim_out()
            expected = self.layers[ii + 1].dim_in()
            if width != expected:
                raise ValueError(
                    f"Layer {ii} output width ({width}) does not match the dim of layer "
                    f"{ii + 1} input ({expected})."
                )

    def call(self, x: Array) -> Array:
        """Apply all layers in order. An empty network returns its input."""
        for layer in self.layers:
            x = layer(x)
        return x

    def call_until_last(self, x: Array) -> Array:
        """Return the hidden representation before the output layer."""
        for index in range(len(self.layers) - 1):
            x = self.layers[index](x)
        return x

    def call_last(self, x: Array) -> Array:
        """Apply the output layer to the hidden representation."""
        return self.layers[-1](x)

    def clear(self) -> None:
        """Clear the network parameters to zero."""
        for layer in self.layers:
            xp = array_api_compat.array_namespace(layer.w)
            for name in ("w", "b", "idt"):
                value = getattr(layer, name)
                if value is not None:
                    layer.set_weight(name, xp.zeros_like(value))


class EmbeddingNet(NativeNet):
    """The embedding network.

    Parameters
    ----------
    in_dim
        Input dimension.
    neuron
        The number of neurons in each layer. The output dimension
        is the same as the dimension of the last layer.
    activation_function
        The activation function.
    resnet_dt
        Scale the activated residual branch by a learned timestep.
    precision
        Floating point precision for the model parameters.
    seed : int, optional
        Random seed.
    bias : bool, Optional
        Whether to use bias in the embedding layer.
    trainable : bool or list[bool], Optional
        Whether the weights are trainable. If a list, each element
        corresponds to a layer.
    """

    record_version = 2

    def __init__(
        self,
        in_dim: int,
        neuron: list[int] = [24, 48, 96],
        activation_function: str = "tanh",
        resnet_dt: bool = False,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        bias: bool = True,
        trainable: bool | list[bool] = True,
        *,
        _layers: Sequence[dict] | None = None,
    ) -> None:
        if _layers is None:
            flags = layer_trainability(trainable, len(neuron))
            layers: Sequence[NativeLayer | dict] = [
                self._make_layer(
                    width_in,
                    width_out,
                    bias=bias,
                    use_timestep=resnet_dt,
                    activation_function=activation_function,
                    resnet=True,
                    precision=precision,
                    seed=child_seed(seed, idx),
                    trainable=flags[idx],
                )
                for idx, (width_in, width_out) in enumerate(
                    itertools.pairwise([in_dim, *neuron])
                )
            ]
        else:
            layers = _layers
        super().__init__(layers)
        self.in_dim = self.layers[0].dim_in() if self.layers else in_dim
        self.neuron = neuron
        self.activation_function = activation_function
        self.resnet_dt = resnet_dt
        self.precision = precision
        self.bias = bias

    def _make_layer(self, num_in: int, num_out: int, **kwargs: Any) -> NativeLayer:
        return self.layer_cls(num_in, num_out, **kwargs)

    def _network_record(self) -> dict:
        return {
            "@version": self.record_version,
            "in_dim": self.in_dim,
            "neuron": self.neuron.copy(),
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
            "layers": [layer.serialize() for layer in self.layers],
        }

    def serialize(self) -> dict:
        """Resolve embedding precision aliases when writing the record."""
        return {
            "@class": "EmbeddingNetwork",
            **self._network_record(),
            "bias": self.bias,
            "precision": precision_name(self.precision),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "EmbeddingNet":
        """Bind recorded layers directly, including an empty embedding."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), cls.record_version, 1)
        data.pop("@class", None)
        layers = data.pop("layers")
        widths = list(data["neuron"])
        if "out_dim" in data:
            widths.append(data["out_dim"])
        if len(layers) != len(widths):
            raise ValueError(f"Expected {len(widths)} layers, got {len(layers)}.")
        network = cls(_layers=layers, **data)
        if network.in_dim != data["in_dim"] or any(
            layer.dim_out() != width
            for layer, width in zip(network.layers, widths, strict=True)
        ):
            raise ValueError(
                f"Stored layer widths do not match input {data['in_dim']} and outputs {widths}."
            )
        return network


class FittingNet(EmbeddingNet):
    """Hidden embedding layers followed by a linear output projection.

    Parameters
    ----------
    in_dim
        Input dimension.
    out_dim
        Output dimension
    neuron
        The number of neurons in each hidden layer.
    activation_function
        The activation function.
    resnet_dt
        Scale the activated residual branch by a learned timestep.
    precision
        Floating point precision for the model parameters.
    bias_out
        The last linear layer has bias.
    seed : int, optional
        Random seed.
    trainable : bool or list[bool], optional
        One flag for the whole network or one per layer, with the output
        projection last.
    """

    record_version = 1

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        neuron: list[int] = [24, 48, 96],
        activation_function: str = "tanh",
        resnet_dt: bool = False,
        precision: str = DEFAULT_PRECISION,
        bias_out: bool = True,
        seed: int | list[int] | None = None,
        trainable: bool | list[bool] = True,
        *,
        _layers: Sequence[dict] | None = None,
    ) -> None:
        flags = layer_trainability(trainable, len(neuron) + 1)
        super().__init__(
            in_dim,
            neuron=neuron,
            activation_function=activation_function,
            resnet_dt=resnet_dt,
            precision=precision,
            seed=seed,
            trainable=flags[:-1],
            _layers=_layers,
        )
        self.out_dim = out_dim
        if _layers is None:
            self.layers.append(
                self._make_layer(
                    neuron[-1] if neuron else in_dim,
                    out_dim,
                    bias=bias_out,
                    use_timestep=False,
                    activation_function=None,
                    resnet=False,
                    precision=precision,
                    seed=child_seed(seed, len(neuron)),
                    trainable=flags[-1],
                )
            )

    @property
    def bias_out(self) -> bool:
        """Whether the final projection includes a bias."""
        return self.layers[-1].b is not None

    def serialize(self) -> dict:
        """Preserve the fitting network's configured precision alias."""
        return {
            "@class": "FittingNetwork",
            **self._network_record(),
            "out_dim": self.out_dim,
            "precision": self.precision,
            "bias_out": self.bias_out,
        }


class ExpertLayer(ExpertWeights, NativeLayer):
    """
    Expert variant of :class:`~deepmd.dpmodel.nn.network.NativeLayer`.

    The affine map of the layer takes the weight of every row (see
    :class:`ExpertWeights`); the activation, the timestep and the residual
    connection are those of the plain layer (:meth:`NativeLayer._activate`).

    Parameters
    ----------
    num_in
        Input width.
    num_out
        Output width.
    n_experts
        Number of experts mixed by the router.
    n_elements
        Number of element increments.
    **kwargs
        Further arguments of the plain layer.
    """

    PLAIN = NativeLayer

    def _set_expert_weight(self, name: str, value: Array | None) -> None:
        self.set_weight(name, value)

    def _plain_weight(self) -> Any:
        return self.w

    def _plain_bias(self) -> Any:
        return self.b

    def call(self, x: Any, weights: Any) -> Any:
        """
        Evaluate the layer with the weight of every row.

        Parameters
        ----------
        x
            Input with shape (R, ..., num_in), whose rows are those of the
            layout of the weights.
        weights
            Weight and bias of this layer for every chunk of rows (see
            :class:`~deepmd.dpmodel.nn.expert_linear.ChunkWeights`).

        Returns
        -------
        Array
            Output with shape (R, ..., num_out).
        """
        return self._activate(x, self._affine(x, weights))

    def _variable_names(self) -> dict[str, str]:
        return {"weight": "w", "bias": "b"}

    @staticmethod
    def _record_config(data: dict[str, Any]) -> dict[str, Any]:
        # The record of a layer holds its configuration at the top level.
        return data


NativeLayer.expert_cls = ExpertLayer


class ExpertFittingNet(ExpertContainer, FittingNet):
    """
    Fitting network of expert layers.

    The network is one unit of a route (see
    :class:`~deepmd.dpmodel.nn.expert_route.UnitRoute`): its caller enters
    the route and passes the rows of the layout to the forward methods, which
    hand every layer its weights of the route.

    Parameters
    ----------
    *args, **kwargs
        Arguments of :class:`FittingNet`.
    experts
        Number of experts and of element increments ``(n_experts, n_elements)``
        of every layer.
    """

    layer_cls = ExpertLayer

    def __init__(self, *args: Any, experts: Sequence[int], **kwargs: Any) -> None:
        self.experts = expert_counts(experts)
        super().__init__(*args, **kwargs)

    def _make_layer(self, num_in: int, num_out: int, **kwargs: Any) -> ExpertLayer:
        n_experts, n_elements = self.experts
        return self.layer_cls(
            num_in, num_out, n_experts=n_experts, n_elements=n_elements, **kwargs
        )

    def _expert_members(self) -> list[str]:
        return ["layers"]

    def call(self, x: Array, route: Any) -> Array:
        """
        Forward pass with the weights of a route.

        Parameters
        ----------
        x : Array
            The input, whose rows are those of the layout of the route.
        route : UnitRoute
            The weights of the layers.

        Returns
        -------
        Array
            The output.
        """
        return self.call_last(self.call_until_last(x, route), route)

    def call_until_last(self, x: Array, route: Any) -> Array:
        """
        Return the output before the last layer.

        Parameters
        ----------
        x : Array
            The input, whose rows are those of the layout of the route.
        route : UnitRoute
            The weights of the layers.

        Returns
        -------
        Array
            The output before the last layer.
        """
        for index in range(len(self.layers) - 1):
            x = self.layers[index](x, route.map(index))
        return x

    def call_last(self, x: Array, route: Any) -> Array:
        """
        Return the output of the last layer.

        Parameters
        ----------
        x : Array
            The output before the last layer, as returned by
            :meth:`call_until_last`.
        route : UnitRoute
            The weights of the layers.

        Returns
        -------
        Array
            The output of the network.
        """
        return self.layers[-1](x, route.map(len(self.layers) - 1))

    def serialize(self) -> dict:
        """Serialize the network to a dict.

        A network whose layers were merged into plain layers serializes as
        the plain fitting network.
        """
        data = super().serialize()
        if self.experts is not None:
            data.update({"@class": "ExpertFittingNetwork", "experts": self.experts})
        return data


class NetworkCollection:
    """A collection of networks for multiple elements.

    The number of dimensions for types might be 0, 1, or 2.
    - 0: embedding or fitting with type embedding, in ()
    - 1: embedding with type_one_side, or fitting, in (type_i)
    - 2: embedding without type_one_side, in (type_i, type_j)

    Parameters
    ----------
    ndim : int
        The number of dimensions.
    network_type : str, optional
        The type of the network.
    networks : sequence, optional
        The networks or portable records to initialize with.
    """

    NETWORK_TYPE_MAP: ClassVar[dict[str, type]] = {
        "network": NativeNet,
        "embedding_network": EmbeddingNet,
        "fitting_network": FittingNet,
        "expert_fitting_network": ExpertFittingNet,
    }

    def __init__(
        self,
        ndim: int,
        ntypes: int,
        network_type: str = "network",
        networks: Sequence[NativeNet | dict | None] = (),
    ) -> None:
        self.ndim = ndim
        self.ntypes = ntypes
        self.network_type = self.NETWORK_TYPE_MAP[network_type]
        self._bind_networks(module_list(self, [None] * (ntypes**ndim)))
        for ii, network in enumerate(networks):
            self[ii] = network
        if len(networks) and all(net is not None for net in networks):
            self.check_completeness()

    def _bind_networks(self, networks: list[NativeNet | None]) -> None:
        self._networks = networks

    def check_completeness(self) -> None:
        """Check whether the collection is complete.

        Raises
        ------
        RuntimeError
            If the collection is incomplete.
        """
        for tt in itertools.product(range(self.ntypes), repeat=self.ndim):
            if self[tuple(tt)] is None:
                raise RuntimeError(f"network for {tt} not found")

    def slot_index(self, key: int | tuple[int, ...] | str) -> int:
        """Return the storage slot with the first species varying fastest.

        Initialization seeds instead follow product order, with the last
        species varying fastest. Integer keys index the sequence directly.
        String keys encode a prefix followed by underscore-separated types.
        """
        if isinstance(key, int):
            return key
        if isinstance(key, str):
            key = tuple(int(index) for index in key.split("_")[1:])
        if not isinstance(key, tuple):
            raise TypeError(key)
        if len(key) != self.ndim:
            raise KeyError(
                f"key {key} has length {len(key)}, expected ndim {self.ndim}"
            )
        if any(not 0 <= index < self.ntypes for index in key):
            raise KeyError(
                f"key {key} contains type indices outside [0, {self.ntypes})"
            )
        return sum(index * self.ntypes**axis for axis, index in enumerate(key))

    def __getitem__(self, key: int | tuple[int, ...] | str) -> Any:
        return self._networks[self.slot_index(key)]

    def __setitem__(self, key: int | tuple[int, ...] | str, value: Any) -> None:
        if isinstance(value, dict):
            value = self.network_type.deserialize(value)
        elif value is not None and not isinstance(value, self.network_type):
            raise TypeError(value)
        self._networks[self.slot_index(key)] = value

    def serialize(self) -> dict:
        """Preserve empty slots and the registered network type."""
        network_type_map_inv = {v: k for k, v in self.NETWORK_TYPE_MAP.items()}
        network_type_name = network_type_map_inv[self.network_type]
        return {
            "@class": "NetworkCollection",
            "@version": 1,
            "ndim": self.ndim,
            "ntypes": self.ntypes,
            "network_type": network_type_name,
            "networks": [
                nn.serialize() if nn is not None else None for nn in self._networks
            ],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NetworkCollection":
        """Restore the collection in storage order."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 1, 1)
        data.pop("@class", None)
        return cls(**data)
