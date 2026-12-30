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

from deepmd.dpmodel import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    NativeOP,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_add_at,
    xp_bincount,
    xp_erf,
    xp_sigmoid,
)
from deepmd.dpmodel.binding import (
    module_list,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.nn.expert_linear import (
    ExpertContainer,
    ExpertWeights,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.utils.version import (
    check_version_compatibility,
)


def sigmoid_t(x: Array) -> Array:
    """Sigmoid."""
    return xp_sigmoid(x)


def softplus_t(x: Array) -> Array:
    """Numerically stable softplus."""
    xp = array_api_compat.array_namespace(x)
    positive = x > 0
    exp_neg_abs = xp.exp(xp.where(positive, -x, x))
    tail = xp.log1p(exp_neg_abs)
    return xp.where(positive, x + tail, tail)


class Identity(NativeOP):
    r"""Identity map :math:`y=x`."""

    def __init__(self) -> None:
        super().__init__()

    def call(self, x: Array) -> Array:
        """The Identity operation layer."""
        return x

    def serialize(self) -> dict:
        return {
            "@class": "Identity",
            "@version": 1,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Identity":
        return cls()


class NativeLayer(NativeOP):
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
    ) -> None:
        self.trainable = trainable
        prec = PRECISION_DICT[precision.lower()]
        self.precision = precision
        # A timestep scales the branch only for compatible residual widths.
        use_timestep = use_timestep and (num_out == num_in or num_out == num_in * 2)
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
        self._set_weight("w", weight)
        self._set_weight("b", offset)
        self._set_weight("idt", timestep)
        self.activation_function = (
            activation_function if activation_function is not None else "none"
        )
        self.resnet = resnet
        self.check_type_consistency()
        self.check_shape_consistency()

    def _set_weight(self, name: str, value: Array | None) -> None:
        """Frozen affine weights are persistent buffers in the model checkpoint."""
        if self.trainable:
            set_parameter(self, name, value)
        else:
            set_buffer(self, name, value)

    def serialize(self) -> dict:
        """Serialize the layer to a dict.

        Returns
        -------
        dict
            The serialized layer.
        """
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
            # make deterministic
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "trainable": self.trainable,
            "@variables": data,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NativeLayer":
        """Deserialize the layer from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 2, 1)
        data.pop("@class", None)
        variables = data.pop("@variables")
        assert variables["w"] is not None and len(variables["w"].shape) == 2
        num_in, num_out = variables["w"].shape
        obj = cls(num_in, num_out, **data)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, Any]) -> None:
        self._set_weight("w", variables["w"])
        for name in ("b", "idt"):
            value = variables.get(name)
            self._set_weight(name, None if value is None else value.ravel())
        self.check_shape_consistency()

    def check_shape_consistency(self) -> None:
        if self.b is not None and self.w.shape[1] != self.b.shape[0]:
            raise ValueError(
                f"dim 1 of w {self.w.shape[1]} is not equal to shape "
                f"of b {self.b.shape[0]}",
            )
        if self.idt is not None and self.w.shape[1] != self.idt.shape[0]:
            raise ValueError(
                f"dim 1 of w {self.w.shape[1]} is not equal to shape "
                f"of idt {self.idt.shape[0]}",
            )

    def check_type_consistency(self) -> None:
        precision = self.precision

        def check_var(var: Array | None) -> None:
            if var is not None:
                # Precision aliases (e.g. double and float64) denote one
                # dtype even when their framework-specific names differ.
                dtype_name = str(var.dtype).split(".")[-1]
                assert PRECISION_DICT[dtype_name] is PRECISION_DICT[precision]

        check_var(self.w)
        check_var(self.b)
        check_var(self.idt)

    def __setitem__(self, key: str, value: Any) -> None:
        if key in ("w", "matrix"):
            self._set_weight("w", value)
        elif key in ("b", "bias"):
            self._set_weight("b", value)
        elif key == "idt":
            self._set_weight("idt", value)
        elif key == "activation_function":
            self.activation_function = value
        elif key == "resnet":
            self.resnet = value
        elif key == "precision":
            self.precision = value
        else:
            raise KeyError(key)

    def __getitem__(self, key: str) -> Any:
        if key in ("w", "matrix"):
            return self.w
        elif key in ("b", "bias"):
            return self.b
        elif key == "idt":
            return self.idt
        elif key == "activation_function":
            return self.activation_function
        elif key == "resnet":
            return self.resnet
        elif key == "precision":
            return self.precision
        elif key == "trainable":
            return self.trainable
        else:
            raise KeyError(key)

    def dim_in(self) -> int:
        return self.w.shape[0]

    def dim_out(self) -> int:
        return self.w.shape[1]

    def call(self, x: Array) -> Array:
        r"""Evaluate the affine, activation, timestep, and residual operations.

        In compact form, this returns
        :math:`\mathbf y=\mathbf r(\mathbf x)+
        \mathbf d\odot\boldsymbol\phi(\mathbf x\mathbf W+\mathbf b)`, where
        :math:`\mathbf r` is the configured identity/duplicated residual and
        :math:`\mathbf d=\mathbf 1` when no timestep is used.

        Parameters
        ----------
        x : Array
            The input.

        Returns
        -------
        np.ndarray
            The output.
        """
        if self.w is None or self.activation_function is None:
            raise ValueError("w, b, and activation_function must be set")
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        w = xp.asarray(self.w[...], device=device)
        y = xp.matmul(x, w)
        if self.b is not None:
            y = y + xp.asarray(self.b[...], device=device)
        return self._activate(x, y)

    def _activate(self, x: Array, y: Array) -> Array:
        r"""Apply the activation, timestep, and residual operations to the affine output.

        Parameters
        ----------
        x : Array
            The input of the layer.
        y : Array
            The affine output :math:`\mathbf x\mathbf W+\mathbf b`.

        Returns
        -------
        Array
            The output of the layer.
        """
        y = self._activated_branch(x, y)
        if not self.resnet:
            return y
        width_in, width_out = self.w.shape
        if width_out == width_in:
            return y + x
        if width_out == 2 * width_in:
            xp = array_api_compat.array_namespace(x)
            return y + xp.concat([x, x], axis=-1)
        return y

    def _activated_branch(self, x: Array, y: Array) -> Array:
        xp = array_api_compat.array_namespace(x)
        if y.dtype != x.dtype:
            # NumPy matrix multiplication can promote bfloat16 inputs.
            y = xp.astype(y, x.dtype)
        y = get_activation_fn(self.activation_function)(y)
        if self.idt is not None:
            y = y * xp.asarray(self.idt, device=array_api_compat.device(x))
        return y


def silu_transition(name: str) -> tuple[float, float, float]:
    """Return the threshold, slope and value for a smooth SiLU-to-tanh join."""
    threshold = float(name.split(":")[-1]) if ":" in name else 3.0
    sigmoid = 1.0 / (1.0 + math.exp(-threshold))
    value = threshold * sigmoid
    return threshold, sigmoid + value * (1.0 - sigmoid), value


def get_activation_fn(activation_function: str) -> Callable[[Array], Array]:
    """Resolve an activation function for Array API inputs."""
    activation_function = activation_function.lower()
    if activation_function == "tanh":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return xp.tanh(x)

        return fn
    elif activation_function == "relu":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            # https://stackoverflow.com/a/47936476/9567349
            return x * xp.astype(x > 0, x.dtype)

        return fn
    elif activation_function in ("gelu", "gelu_tf"):

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return (
                0.5
                * x
                * (1 + xp.tanh(xp.sqrt(xp.asarray(2 / xp.pi)) * (x + 0.044715 * x**3)))
            )

        return fn
    elif activation_function == "gelu_erf":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            # Exact GELU, x * Phi(x). deepmd's "gelu"/"gelu_tf" are the tanh
            # approximation, which differs from this by up to 4.7e-4 per element.
            return 0.5 * x * (1 + xp_erf(x / xp.sqrt(xp.asarray(2.0, dtype=x.dtype))))

        return fn
    elif activation_function == "relu6":

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return xp.where(
                x < 0, xp.full_like(x, 0), xp.where(x > 6, xp.full_like(x, 6), x)
            )

        return fn
    elif activation_function == "softplus":
        return softplus_t
    elif activation_function == "sigmoid":
        return sigmoid_t
    elif activation_function == "silu":

        def fn(x: Array) -> Array:
            return x * sigmoid_t(x)

        return fn
    elif activation_function.startswith("silut") or activation_function.startswith(
        "custom_silu"
    ):
        threshold, slope, const = silu_transition(activation_function)

        def fn(x: Array) -> Array:
            xp = array_api_compat.array_namespace(x)
            return xp.where(
                x < threshold,
                x * sigmoid_t(x),
                xp.tanh(slope * (x - threshold)) + const,
            )

        return fn
    elif activation_function in ("none", "linear"):

        def fn(x: Array) -> Array:
            return x

        return fn
    else:
        raise NotImplementedError(activation_function)


class LayerNorm(NativeLayer):
    r"""Implementation of layer normalization.

    For features normalized over the final axes, this layer computes

    .. math::

       \mathbf y=\boldsymbol\gamma\odot
       \frac{\mathbf x-\mu}{\sqrt{\sigma^2+\epsilon}}+\boldsymbol\beta,

    where :math:`\mu` and :math:`\sigma^2` are the mean and variance over
    those axes.

    Parameters
    ----------
    num_in : int
        The input dimension of the layer.
    eps : float, optional
        A small value added to prevent division by zero in calculations.
    uni_init : bool, optional
        If initialize the weights to be zeros and ones.
    trainable : bool, optional
        If the weights are trainable.
    precision : str, optional
        The precision of the layer.
    seed : int, optional
        Random seed.
    """

    def __init__(
        self,
        num_in: int,
        eps: float = 1e-5,
        uni_init: bool = True,
        trainable: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
    ) -> None:
        self.eps = eps
        self.uni_init = uni_init
        self.num_in = num_in
        self.precision = precision
        self.trainable = trainable
        prec = PRECISION_DICT[precision.lower()]
        if uni_init:
            weight = np.ones(num_in, dtype=prec)
            bias = np.zeros(num_in, dtype=prec)
        else:
            rng = np.random.default_rng(seed)
            weight = rng.normal(size=num_in, scale=1.0 / np.sqrt(num_in + 1)).astype(
                prec
            )
            bias = rng.normal(size=num_in).astype(prec)
        self._set_weight("w", weight)
        self._set_weight("b", bias)
        self.idt = None
        self.activation_function = "none"
        self.resnet = False

    def serialize(self) -> dict:
        """Serialize the layer to a dict.

        Returns
        -------
        dict
            The serialized layer.
        """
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
        """Deserialize the layer from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 1, 1)
        data.pop("@class", None)
        variables = data.pop("@variables")
        if variables["w"] is not None:
            assert len(variables["w"].shape) == 1
        if variables["b"] is not None:
            assert len(variables["b"].shape) == 1
        (num_in,) = variables["w"].shape
        obj = cls(num_in, **data)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, Any]) -> None:
        self._set_weight("w", variables["w"])
        self._set_weight("b", variables["b"])
        self.check_shape_consistency()

    def check_shape_consistency(self) -> None:
        if self.b is not None and self.w.shape[0] != self.b.shape[0]:
            raise ValueError(
                f"dim 0 of w {self.w.shape[0]} is not equal to shape "
                f"of b {self.b.shape[0]}",
            )

    def __setitem__(self, key: str, value: Any) -> None:
        if key in ("w", "matrix"):
            self._set_weight("w", value)
        elif key in ("b", "bias"):
            self._set_weight("b", value)
        elif key == "trainable":
            self.trainable = value
        elif key == "precision":
            self.precision = value
        elif key == "eps":
            self.eps = value
        else:
            raise KeyError(key)

    def __getitem__(self, key: str) -> Any:
        if key in ("w", "matrix"):
            return self.w
        elif key in ("b", "bias"):
            return self.b
        elif key == "trainable":
            return self.trainable
        elif key == "precision":
            return self.precision
        elif key == "eps":
            return self.eps
        else:
            raise KeyError(key)

    def dim_out(self) -> int:
        return self.w.shape[0]

    def call(self, x: Array) -> Array:
        r"""Normalize :math:`\mathbf x` and apply learned scale and shift.

        Parameters
        ----------
        x : Array
            The input.

        Returns
        -------
        np.ndarray
            The output.
        """
        return self._normalize(x, (self.num_in,), self.w, self.b, self.eps)

    @staticmethod
    def _normalize(
        x: Array,
        shape: tuple[int, ...],
        weight: Array | None = None,
        bias: Array | None = None,
        eps: float = 1e-5,
    ) -> Array:
        xp = array_api_compat.array_namespace(x)
        # An empty batch has no moments to compute. Keep the affine map
        # connected so that its parameters receive empty sums as gradients.
        if any(isinstance(d, int) and d == 0 for d in x.shape[: -len(shape)]):
            x_normalized = x
        else:
            axes = tuple(range(-len(shape), 0))
            mean = xp.mean(x, axis=axes, keepdims=True)
            var = xp.var(x, axis=axes, keepdims=True)
            x_normalized = (x - mean) / xp.sqrt(var + eps)
        if weight is not None and bias is not None:
            x_normalized = x_normalized * weight + bias
        return x_normalized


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
        """Serialize the network to a dict.

        Returns
        -------
        dict
            The serialized network.
        """
        return {
            "@class": "NN",
            "@version": 1,
            "layers": [layer.serialize() for layer in self.layers],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NativeNet":
        """Deserialize the network from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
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
                    f"The dim of layer {ii} output ({width}) does not match the dim of layer "
                    f"{ii + 1} input ({expected})."
                )

    def call(self, x: Array) -> Array:
        """Forward pass.

        Parameters
        ----------
        x : Array
            The input.

        Returns
        -------
        np.ndarray
            The output.
        """
        for layer in self.layers:
            x = layer(x)
        return x

    def call_until_last(self, x: Array) -> Array:
        """Return the output before last layer.

        Parameters
        ----------
        x : Array
            The input.

        Returns
        -------
        np.ndarray
            The output before last layer.
        """
        for index in range(len(self.layers) - 1):
            x = self.layers[index](x)
        return x

    def call_last(self, x: Array) -> Array:
        """Return the output of the last layer.

        Parameters
        ----------
        x : Array
            The output before last layer, as returned by
            :meth:`call_until_last`.

        Returns
        -------
        np.ndarray
            The output of the network.
        """
        return self.layers[-1](x)

    def clear(self) -> None:
        """Clear the network parameters to zero."""
        for layer in self.layers:
            xp = array_api_compat.array_namespace(layer.w)
            for name in ("w", "b", "idt"):
                value = layer[name]
                if value is not None:
                    layer[name] = xp.zeros_like(value)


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
        Use time step at the resnet architecture.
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
    ) -> None:
        if isinstance(trainable, bool):
            trainable = [trainable] * len(neuron)
        layers = [
            self._make_layer(
                width_in,
                width_out,
                bias=bias,
                use_timestep=resnet_dt,
                activation_function=activation_function,
                resnet=True,
                precision=precision,
                seed=child_seed(seed, idx),
                trainable=trainable[idx],
            )
            for idx, (width_in, width_out) in enumerate(
                itertools.pairwise([in_dim, *neuron])
            )
        ]
        super().__init__(layers)
        self.in_dim = in_dim
        self.neuron = neuron
        self.activation_function = activation_function
        self.resnet_dt = resnet_dt
        self.precision = precision
        self.bias = bias

    def _make_layer(self, num_in: int, num_out: int, **kwargs: Any) -> NativeLayer:
        return self.layer_cls(num_in, num_out, **kwargs)

    def serialize(self) -> dict:
        """Serialize the network to a dict.

        Returns
        -------
        dict
            The serialized network.
        """
        return {
            "@class": "EmbeddingNetwork",
            "@version": self.record_version,
            "in_dim": self.in_dim,
            "neuron": self.neuron.copy(),
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
            "bias": self.bias,
            # make deterministic
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "layers": [layer.serialize() for layer in self.layers],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "EmbeddingNet":
        """Deserialize the network from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), cls.record_version, 1)
        data.pop("@class", None)
        layers = data.pop("layers")
        obj = cls(**data)
        obj.layers = module_list(
            obj, [cls.layer_cls.deserialize(layer) for layer in layers]
        )
        obj.check_shape_consistency()
        return obj


class FittingNet(EmbeddingNet):
    """The fitting network. It may be implemented as an embedding
    net connected with a linear output layer.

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
        Use time step at the resnet architecture.
    precision
        Floating point precision for the model parameters.
    bias_out
        The last linear layer has bias.
    seed : int, optional
        Random seed.
    trainable : bool or list[bool], optional
        Whether the network is trainable.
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
    ) -> None:
        if trainable is None:
            trainable = [True] * (len(neuron) + 1)
        elif isinstance(trainable, bool):
            trainable = [trainable] * (len(neuron) + 1)
        super().__init__(
            in_dim,
            neuron=neuron,
            activation_function=activation_function,
            resnet_dt=resnet_dt,
            precision=precision,
            seed=seed,
            trainable=trainable[:-1],
        )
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
                trainable=trainable[-1],
            )
        )
        self.out_dim = out_dim
        self.bias_out = bias_out

    def serialize(self) -> dict:
        """Serialize the network to a dict.

        Returns
        -------
        dict
            The serialized network.
        """
        return {
            "@class": "FittingNetwork",
            "@version": self.record_version,
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "neuron": self.neuron.copy(),
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
            "precision": self.precision,
            "bias_out": self.bias_out,
            "layers": [layer.serialize() for layer in self.layers],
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

    def __init__(
        self,
        num_in: int,
        num_out: int,
        *,
        n_experts: int = 0,
        n_elements: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_experts=n_experts,
            n_elements=n_elements,
            num_in=num_in,
            num_out=num_out,
            **kwargs,
        )

    def _set_expert_weight(self, name: str, value: Array | None) -> None:
        self._set_weight(name, value)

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
        self.experts = [int(n) for n in experts]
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

    # subclass may override this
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

    def _convert_key(self, key: int | tuple[int, ...] | str) -> int:
        """Flatten a type tuple with the first species varying fastest."""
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
        return self._networks[self._convert_key(key)]

    def __setitem__(self, key: int | tuple[int, ...] | str, value: Any) -> None:
        if isinstance(value, dict):
            value = self.network_type.deserialize(value)
        elif value is not None and not isinstance(value, self.network_type):
            raise TypeError(value)
        self._networks[self._convert_key(key)] = value

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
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
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 1, 1)
        data.pop("@class", None)
        return cls(**data)


def aggregate(  # noqa: ANN201
    data,  # noqa: ANN001
    owners,  # noqa: ANN001
    average: bool = True,
    num_owner: int | None = None,
):
    """
    Aggregate rows in data by specifying the owners.

    Parameters
    ----------
    data : data tensor to aggregate [n_row, feature_dim]
    owners : specify the owner of each row [n_row, 1]
    average : if True, average the rows, if False, sum the rows.
        Default = True
    num_owner : the number of owners, this is needed if the
        max idx of owner is not presented in owners tensor
        Default = None

    Returns
    -------
    output: [num_owner, feature_dim]
    """
    xp = array_api_compat.array_namespace(data, owners)
    dev = array_api_compat.device(data)
    if num_owner is None or average:
        # Averaging needs the owner population:
        #   avg[o] = sum_{r: owners[r] = o} data[r] / count[o].
        # If num_owner is omitted, bincount also determines the output length.
        bin_count = xp_bincount(owners)
        bin_count = xp.where(bin_count == 0, xp.ones_like(bin_count), bin_count)
        if num_owner is not None and bin_count.shape[0] != num_owner:
            difference = num_owner - bin_count.shape[0]
            bin_count = xp.concat(
                [bin_count, xp.ones(difference, dtype=bin_count.dtype, device=dev)]
            )
        else:
            num_owner = bin_count.shape[0]
    else:
        # Sum-reduction with a known owner count only needs:
        #   out[o] = sum_{r: owners[r] = o} data[r].
        bin_count = None

    output = xp.zeros((num_owner, data.shape[1]), dtype=data.dtype, device=dev)
    output = xp_add_at(output, owners, data)

    if average:
        assert bin_count is not None
        output = xp.transpose(xp.transpose(output) / bin_count)

    return output


def get_graph_index(
    nlist: Array,
    nlist_mask: Array,
    a_nlist_mask: Array,
    nall: int,
    use_loc_mapping: bool = True,
) -> tuple[Array, Array]:
    """Index flattened edge and angle messages in frame and slot order.

    Parameters
    ----------
    nlist
        Neighbor indices with shape (nf, nloc, nnei). Padding addresses
        atom zero. With local mapping, indices already address local owners.
    nlist_mask
        Valid edge slots with shape (nf, nloc, nnei).
    a_nlist_mask
        Angular eligibility within the edge prefix, with shape (nf, nloc, na).
    nall
        Number of extended atoms per frame.
    use_loc_mapping
        Whether neighbor indices refer to local atoms.

    Returns
    -------
    edge_index
        Center and neighbor rows with shape (2, E).
    angle_index
        Center rows and edge pairs (ij, ik) with shape (3, A). Both orders
        and the diagonal participate in the angular reduction.
    """
    xp = array_api_compat.array_namespace(nlist, a_nlist_mask)
    nf, nloc, _ = nlist.shape
    na = a_nlist_mask.shape[2]
    dev = array_api_compat.device(nlist)
    centers = xp.arange(nf * nloc, dtype=nlist.dtype, device=dev)
    centers = xp.reshape(centers, (nf, nloc))
    offset = xp.arange(nf, dtype=nlist.dtype, device=dev) * (
        nloc if use_loc_mapping else nall
    )
    owner = xp.broadcast_to(centers[:, :, None], nlist.shape)
    neighbor = nlist + offset[:, None, None]
    valid = xp.astype(nlist_mask, xp.bool, copy=False)
    edge_index = xp.stack([owner[valid], neighbor[valid]])
    # The prefix count gives the compact edge ID of every valid slot,
    # including when exclusions leave holes in the angular prefix.
    flags = xp.astype(xp.reshape(valid, (-1,)), nlist.dtype)
    slots = xp.cumulative_sum(flags, dtype=nlist.dtype) - 1
    prefix = xp.reshape(slots, nlist.shape)[:, :, :na]
    shape = (nf, nloc, na, na)
    center = xp.broadcast_to(centers[:, :, None, None], shape)
    ij = xp.broadcast_to(prefix[:, :, :, None], shape)
    ik = xp.broadcast_to(prefix[:, :, None, :], shape)
    pairs = xp.logical_and(a_nlist_mask[:, :, :, None], a_nlist_mask[:, :, None, :])
    angle_index = xp.stack([center[pairs], ij[pairs], ik[pairs]])
    return edge_index, angle_index
