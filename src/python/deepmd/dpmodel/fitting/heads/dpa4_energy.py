# SPDX-License-Identifier: LGPL-3.0-or-later
"""SeZM (DPA4) GLU energy fitting network with PyTorch state-dict names."""

import math
from collections.abc import (
    Iterator,
    Sequence,
)
from typing import (
    Any,
    ClassVar,
)

import array_api_compat
import numpy as np
import torch

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.fitting.projection.by_element import (
    ElementRows,
)
from deepmd.dpmodel.fitting.projection.conditioning import (
    fitting_input_width,
    fold_case_columns,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.nn.experts.configuration import (
    expert_counts,
)
from deepmd.dpmodel.nn.experts.linear import (
    MAP_EXPERT_ATTRS,
    ExpertContainer,
    ExpertWeights,
    linear_with_experts,
    map_args,
)
from deepmd.dpmodel.nn.layers.activation import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
    NetworkCollection,
    resolve_swiglu_hidden_width,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)
from deepmd.dpmodel.nn.state.parameters import (
    parameter,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.options.model.fitting import (
    valid_hidden_widths,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_matmul,
)


class CaseFiLMConditioner(torch.nn.Module):
    """Generate per-case scales and shifts for the fitting features."""

    adam_case_film_scale_strength_log: Array
    adam_case_film_shift_strength_log: Array

    def __init__(
        self,
        *,
        dim_case_embd: int,
        dim_descrpt: int,
        target_dims: list[int],
        activation_function: str,
        precision: str,
        seed: int | list[int] | None,
        trainable: bool,
        variables: dict[str, Array] | None = None,
    ) -> None:
        super().__init__()
        self.dim_case_embd = dim_case_embd
        self.dim_descrpt = dim_descrpt
        self.target_dims = list(target_dims)
        self.activation_function = activation_function
        self.precision = precision
        self.trainable = trainable
        self.code_dim = 4 * dim_descrpt
        hidden_dim = 32 * math.ceil(4 * dim_case_embd / 32)
        self.case_layer1 = NativeLayer(
            dim_case_embd,
            hidden_dim,
            bias=False,
            use_timestep=False,
            activation_function=activation_function,
            resnet=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
            _variables=(
                {"w": variables["case_layer1.matrix"]}
                if variables is not None
                else None
            ),
        )
        self.case_layer2 = NativeLayer(
            hidden_dim,
            self.code_dim,
            bias=False,
            use_timestep=False,
            activation_function=None,
            resnet=False,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
            _variables=(
                {"w": variables["case_layer2.matrix"]}
                if variables is not None
                else None
            ),
        )
        if variables is not None:
            self._set_modulation(
                [variables[f"projectors.{i}"] for i in range(len(target_dims))],
                variables["adam_case_film_scale_strength_log"],
                variables["adam_case_film_shift_strength_log"],
            )
            return
        dtype = PRECISION_DICT[precision]
        self._set_modulation(
            [
                np.zeros((self.code_dim, 2 * target_dim), dtype=dtype)
                for target_dim in target_dims
            ],
            np.full(len(target_dims), math.log(0.01), dtype=dtype),
            np.full(len(target_dims), math.log(0.01), dtype=dtype),
        )

    def _set_modulation(
        self, projectors: list[Array], scale_log: Array, shift_log: Array
    ) -> None:
        self.projectors = torch.nn.ParameterList(
            parameter(self, value, trainable=self.trainable) for value in projectors
        )
        self.adam_case_film_scale_strength_log = parameter(
            self, scale_log, trainable=self.trainable
        )
        self.adam_case_film_shift_strength_log = parameter(
            self, shift_log, trainable=self.trainable
        )

    def expanded_input_weights(
        self, source: "CaseFiLMConditioner", block: slice
    ) -> dict[torch.Tensor, torch.Tensor]:
        """Preserve case modulation when the descriptor gains a block of features."""
        # The latent code has no physical ordering. Keep its existing prefix
        # and let the additional units learn through initially zero projections.
        code = self.case_layer2.w.detach().clone()
        code[:, : source.code_dim] = source.case_layer2.w
        weights = {self.case_layer2.w: code}
        for index, (old, new) in enumerate(
            zip(source.projectors, self.projectors, strict=True)
        ):
            value = torch.zeros_like(new)
            active = value[: source.code_dim]
            if index == 0:
                # The input gain and shift each follow the descriptor layout.
                # Hidden layers retain both their sizes and feature order.
                before = old.view(source.code_dim, 2, -1)
                after = active.view(source.code_dim, 2, -1)
                after[..., : block.start] = before[..., : block.start]
                after[..., block.stop :] = before[..., block.start :]
            else:
                active.copy_(old)
            weights[new] = value
        return weights

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_case_film_scale_strength_log, "adam"
        yield self.adam_case_film_shift_strength_log, "adam"

    def forward(self, case_embd: Array) -> Array:
        """Encode one case vector with shape (K,) into shape (1, 4*dim_descrpt)."""
        xp = array_api_compat.array_namespace(case_embd)
        code = xp.reshape(case_embd, (1, self.dim_case_embd))
        return self.case_layer2(self.case_layer1(code))

    def modulation(self, case_code: Array, target_idx: int) -> tuple[Array, Array]:
        """Return the fractional gain and shift for one target's feature axis."""
        xp = array_api_compat.array_namespace(case_code)
        device = array_api_compat.device(case_code)

        def target(values: Array) -> Array:
            return xp_asarray_nodetach(xp, values[target_idx], device=device)

        film = xp_matmul(case_code, target(self.projectors))[0]
        dim = self.target_dims[target_idx]
        scale = xp.exp(target(self.adam_case_film_scale_strength_log))
        shift = xp.exp(target(self.adam_case_film_shift_strength_log))
        return scale * xp.tanh(film[:dim]), shift * xp.tanh(film[dim:])

    def modulate(self, xx: Array, case_code: Array, target_idx: int) -> Array:
        """Apply the gain as a residual to retain small increments at low precision."""
        gain, shift = self.modulation(case_code, target_idx)
        return xx + xx * gain + shift

    def variables(self) -> dict[str, np.ndarray]:
        """Return weights under the PyTorch conditioner state-dict keys."""
        return {
            "case_layer1.matrix": to_numpy_array(self.case_layer1.w),
            "case_layer2.matrix": to_numpy_array(self.case_layer2.w),
            "adam_case_film_scale_strength_log": to_numpy_array(
                self.adam_case_film_scale_strength_log
            ),
            "adam_case_film_shift_strength_log": to_numpy_array(
                self.adam_case_film_shift_strength_log
            ),
            **{
                f"projectors.{i}": to_numpy_array(weight)
                for i, weight in enumerate(self.projectors)
            },
        }


class GLUFittingNet(ExpertContainer, torch.nn.Module):
    r"""
    GLU-based fitting network for SeZM.

    Each hidden layer splits its affine output into a value and a gate.  For
    input :math:`\mathbf x^{(l)}`, the update is

    .. math::
        [\mathbf v^{(l)},\mathbf g^{(l)}]
        = \mathbf x^{(l)}\mathbf W^{(l)}+\mathbf b^{(l)},
        \qquad
        \mathbf x^{(l+1)}=\mathbf v^{(l)}\odot
        \phi(\mathbf g^{(l)}),

    followed by the output projection

    .. math::
        \mathbf y=\mathbf x^{(L)}\mathbf W^{\mathrm{out}}
        +\mathbf b^{\mathrm{out}}.

    Parameters
    ----------
    in_dim
        Input dimension.
    out_dim
        Output dimension.
    neuron
        Hidden layer sizes. Empty list means direct linear projection.
    activation_function
        Activation function used for GLU gating.
    resnet_dt
        Reserved for compatibility; not used in GLU layers.
    precision
        Numerical precision.
    bias_out
        Whether the output layer uses bias.
    seed
        Random seed.
    trainable
        Whether the complete network is trainable. A list is combined with
        ``all`` to match the PyTorch SeZM fitting contract.
    descriptor_dim
        Descriptor feature width, excluding frame and atomic parameters.
    dim_case_embd
        Case one-hot width.
    case_film_embd
        Whether to use case FiLM instead of input concatenation.
    experts
        Number of experts and of element increments ``(n_experts, n_elements)``
        of every layer (see
        :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`); None
        builds plain layers. The network is then one unit of a route, whose
        caller enters the route and passes the rows of the layout.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        neuron: list[int] | None = None,
        activation_function: str = "silu",
        resnet_dt: bool = False,
        precision: str = DEFAULT_PRECISION,
        bias_out: bool = False,
        seed: int | list[int] | None = None,
        trainable: bool | list[bool] = True,
        descriptor_dim: int | None = None,
        dim_case_embd: int = 0,
        case_film_embd: bool = False,
        experts: Sequence[int] | None = None,
        *,
        _variables: dict[str, Array] | None = None,
    ) -> None:
        super().__init__()
        if neuron is None:
            neuron = []
        if isinstance(trainable, list):
            trainable = all(trainable)
        self.trainable = bool(trainable)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.neuron = [int(nn_dim) for nn_dim in neuron]
        self.activation_function = activation_function
        self.resnet_dt = bool(resnet_dt)
        self.precision = precision
        self.descriptor_dim = (
            self.in_dim if descriptor_dim is None else int(descriptor_dim)
        )
        self.dim_case_embd = int(dim_case_embd)
        self.case_film_embd = bool(case_film_embd and self.dim_case_embd > 0)
        self.experts = None if experts is None else expert_counts(experts)

        def projection(
            prefix: str, index: int, dim_in: int, dim_out: int, bias: bool
        ) -> NativeLayer:
            weights = None
            if _variables is not None:
                weights = {"w": _variables[f"{prefix}.matrix"]}
                if bias:
                    weights["b"] = _variables[f"{prefix}.bias"]
                for name in MAP_EXPERT_ATTRS:
                    key = f"{prefix}.{name}"
                    if key not in _variables:
                        continue
                    if self.experts is None:
                        raise ValueError(f"Unexpected expert parameter {key}.")
                    weights[name] = _variables[key]
            return linear_with_experts(
                NativeLayer,
                self.experts,
                dim_in,
                dim_out,
                bias=bias,
                precision=self.precision,
                seed=child_seed(seed, index),
                trainable=self.trainable,
                _variables=weights,
            )

        # === Step 1. Project the value and gate together ===
        hidden_layers = []
        dim_in = self.in_dim
        for index, width in enumerate(self.neuron):
            hidden_layers.append(
                projection(
                    f"hidden_layers.{index}.linear", index, dim_in, 2 * width, True
                )
            )
            dim_in = width
        self.hidden_layers = torch.nn.ModuleList(hidden_layers)

        # === Step 2. Build optional case FiLM conditioner ===
        self.case_film = (
            CaseFiLMConditioner(
                dim_case_embd=self.dim_case_embd,
                dim_descrpt=self.descriptor_dim,
                target_dims=[self.descriptor_dim, *self.neuron],
                activation_function=self.activation_function,
                precision=self.precision,
                seed=child_seed(seed, len(self.neuron)),
                trainable=trainable,
                variables=(
                    {
                        key.removeprefix("case_film."): value
                        for key, value in _variables.items()
                        if key.startswith("case_film.")
                    }
                    if _variables is not None
                    else None
                ),
            )
            if self.case_film_embd
            else None
        )

        # === Step 3. Build output projection ===
        self.output_layer = projection(
            "output_layer",
            len(self.neuron) + int(self.case_film_embd),
            dim_in,
            self.out_dim,
            bool(bias_out),
        )

    def additive_layers(self) -> Iterator[NativeLayer]:
        """Every hidden projection feeds a product with a feature-dependent gate."""
        yield self.output_layer

    @property
    def bias_out(self) -> bool:
        """Whether the output projection includes a bias."""
        return self.output_layer.b is not None

    def _expert_members(self) -> list[str]:
        return ["hidden_layers", "output_layer"]

    def project_descriptor(self, descriptor: Array) -> tuple[Array, Array]:
        """Split a plain GLU's first affine map into static and dynamic parts.

        Returns the descriptor projection including the bias and the weights
        of the remaining columns. Both stay in the current autograd graph.
        """
        if self.case_film_embd or self.experts is not None or not self.hidden_layers:
            raise ValueError("Descriptor projection requires a plain GLU hidden layer")
        first = self.hidden_layers[0]
        weights = first.w
        static = xp_matmul(descriptor, weights[: self.descriptor_dim]) + first.b
        return static, weights[self.descriptor_dim :]

    def call_until_last(
        self,
        xx: Array,
        case_embd: Array | None = None,
        route: Any = None,
        *,
        projection: tuple[Array, Array] | None = None,
    ) -> Array:
        """Return activations before the output projection.

        ``route`` holds the rows of ``xx`` for a network with ``experts``.
        With :meth:`project_descriptor`, ``xx`` contains only the dynamic columns.
        """
        case_code = None
        if self.case_film_embd:
            assert self.case_film is not None and case_embd is not None
            xp = array_api_compat.array_namespace(xx)
            case_code = self.case_film(
                xp_asarray_nodetach(
                    xp, case_embd, dtype=xx.dtype, device=array_api_compat.device(xx)
                )
            )
            descriptor = self.case_film.modulate(
                xx[..., : self.descriptor_dim], case_code, 0
            )
            xx = xp.concat([descriptor, xx[..., self.descriptor_dim :]], axis=-1)
        act = get_activation_fn(self.activation_function)
        for index, (hidden_dim, layer) in enumerate(
            zip(self.neuron, self.hidden_layers, strict=True)
        ):
            if index == 0 and projection is not None:
                static, weight = projection
                yy = static + xp_matmul(xx, weight)
            else:
                yy = layer(xx, *map_args(route, index))
            val, gate = yy[..., :hidden_dim], yy[..., hidden_dim:]
            xx = val * act(gate)
            if case_code is not None:
                xx = self.case_film.modulate(xx, case_code, index + 1)
        return xx

    def call_last(self, xx: Array, route: Any = None) -> Array:
        """Project the activations of :meth:`call_until_last` to the output."""
        return self.output_layer(xx, *map_args(route, -1))

    def forward(
        self, xx: Array, case_embd: Array | None = None, route: Any = None
    ) -> Array:
        """Forward pass for the GLU fitting net."""
        return self.call_last(self.call_until_last(xx, case_embd, route), route)

    def _named_layers(self) -> dict[str, Any]:
        """The layers keyed by the prefix of their variables."""
        layers = {
            f"hidden_layers.{index}.linear": layer
            for index, layer in enumerate(self.hidden_layers)
        }
        layers["output_layer"] = self.output_layer
        return layers

    def serialize(self) -> dict[str, Any]:
        """Serialize the network using PyTorch state-dict names."""
        variables: dict[str, Any] = {}
        for prefix, layer in self._named_layers().items():
            variables[f"{prefix}.matrix"] = to_numpy_array(layer.w)
            if layer.b is not None:
                variables[f"{prefix}.bias"] = to_numpy_array(layer.b)
            if isinstance(layer, ExpertWeights):
                for name, value in layer._expert_variables().items():
                    variables[f"{prefix}.{name}"] = value
        if self.case_film is not None:
            variables.update(
                {
                    f"case_film.{key}": value
                    for key, value in self.case_film.variables().items()
                }
            )
        return {
            "@class": "GLUFittingNet",
            "@version": 1,
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "neuron": self.neuron.copy(),
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
            "precision": self.precision,
            "bias_out": self.bias_out,
            "trainable": self.trainable,
            "descriptor_dim": self.descriptor_dim,
            "dim_case_embd": self.dim_case_embd,
            "case_film_embd": self.case_film_embd,
            # A plain network keeps the record of the network without experts.
            **({} if self.experts is None else {"experts": self.experts}),
            "@variables": variables,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "GLUFittingNet":
        """Deserialize the network from a dict."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 1, 1)
        data.pop("@class", None)
        variables = data.pop("@variables")
        return cls(**data, _variables=variables)


class SeZMNetworkCollection(NetworkCollection):
    """
    Network collection for SeZM fitting networks.

    Parameters
    ----------
    ndim
        The number of type dimensions.
    ntypes
        Number of atom types.
    network_type
        The network type name. Only "sezm_fitting_network" is supported.
    networks
        The networks to initialize with.
    """

    NETWORK_TYPE_MAP: ClassVar[dict[str, type]] = {
        "sezm_fitting_network": GLUFittingNet,
    }

    def __init__(
        self,
        ndim: int,
        ntypes: int,
        network_type: str = "sezm_fitting_network",
        networks: list[Any] | None = None,
    ) -> None:
        if network_type not in self.NETWORK_TYPE_MAP:
            raise ValueError(f"Unknown network_type: {network_type}")
        if (
            networks is None
            or len(networks) != ntypes**ndim
            or any(net is None for net in networks)
        ):
            raise RuntimeError("SeZMNetworkCollection is incomplete.")
        super().__init__(ndim, ntypes, network_type, networks)

    def slot_index(self, key: int | tuple[int, ...] | str) -> int:
        idx = super().slot_index(key)
        if not (0 <= idx < self.ntypes**self.ndim):
            raise KeyError(
                f"key {key} maps to index {idx}, outside [0, {self.ntypes**self.ndim})"
            )
        return idx

    def fold_case_embedding(self, case_embd: Array) -> None:
        """Absorb a deployed case into the GLU affine maps.

        A fixed FiLM target is an affine map of its features. For a following
        linear layer, ``(x * scale + shift) @ W + b`` equals
        ``x @ (scale[:, None] * W) + shift @ W + b``. Input FiLM modifies
        only descriptor columns, leaving frame and atomic parameters intact.
        """
        case = to_numpy_array(case_embd)
        for index in range(self.ntypes**self.ndim):
            net = self[index]
            layers = [*net.hidden_layers, net.output_layer]
            if net.case_film_embd:
                conditioner = net.case_film
                code = conditioner(case_embd)
                for target_idx, layer in enumerate(layers):
                    gain, shift = conditioner.modulation(code, target_idx)
                    width = gain.shape[0]
                    weight = to_numpy_array(layer.w).copy()
                    bias = (
                        np.zeros(weight.shape[1], dtype=weight.dtype)
                        if layer.b is None
                        else to_numpy_array(layer.b).copy()
                    )
                    bias += to_numpy_array(shift) @ weight[:width]
                    weight[:width] *= 1.0 + to_numpy_array(gain)[:, None]
                    layer.set_weight("w", weight)
                    layer.set_weight("b", bias)
                net.case_film = None
                net.case_film_embd = False
            else:
                net.in_dim = fold_case_columns(layers[0], case)
            net.dim_case_embd = 0


def _with_default_trainable(
    networks: dict[str, Any],
    trainable: bool | list[bool],
) -> dict[str, Any]:
    """Inherit outer trainability for legacy GLU records without that field."""
    return {
        **networks,
        "networks": [
            {"trainable": trainable, **network} if network is not None else None
            for network in networks["networks"]
        ],
    }


def resolve_auto_neuron(
    neuron: list[int] | None = None,
    *,
    dim_descrpt: int,
    numb_fparam: int = 0,
    numb_aparam: int = 0,
    dim_case_embd: int = 0,
    case_film_embd: bool = False,
    use_aparam_as_mask: bool = False,
    **options: Any,
) -> list[int]:
    """Resolve zero widths from the input columns of a GLU fitting configuration."""
    widths = [0] if neuron is None else list(neuron)
    if not valid_hidden_widths(widths, allow_auto=True):
        raise ValueError("fitting_net.neuron entries must be integers >= 0")
    if 0 not in widths:
        return widths
    dim_in = fitting_input_width(
        dim_descrpt,
        numb_fparam,
        numb_aparam,
        dim_case_embd,
        use_aparam_as_mask=use_aparam_as_mask,
        case_film_embd=case_film_embd,
    )
    resolved = resolve_swiglu_hidden_width(dim_in, multiple=32)
    return [resolved if width == 0 else width for width in widths]


@InvarFitting._register_builtin("dpa4_ener")
class SeZMEnergyFittingNet(InvarFitting):
    """
    SeZM energy fitting with GLU hidden layers.

    This uses the same configuration keys as the standard energy fitting
    but replaces hidden MLP layers with GLU blocks. A ``trainable`` list is
    combined with ``all``, matching the PyTorch whole-network freeze contract.
    """

    _network_collection = SeZMNetworkCollection

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        neuron: list[int] | None = None,
        bias_atom_e: Array | None = None,
        resnet_dt: bool = False,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        case_film_embd: bool = False,
        activation_function: str = "silu",
        bias_out: bool = False,
        precision: str = "float32",
        mixed_types: bool = True,
        seed: int | list[int] | None = None,
        type_map: list[str] | None = None,
        default_fparam: list | None = None,
        **kwargs: Any,
    ) -> None:
        neuron = resolve_auto_neuron(
            neuron,
            dim_descrpt=dim_descrpt,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            case_film_embd=case_film_embd,
            use_aparam_as_mask=bool(kwargs.get("use_aparam_as_mask", False)),
        )
        self.case_film_embd = bool(case_film_embd and dim_case_embd > 0)
        super().__init__(
            "energy",
            ntypes,
            dim_descrpt,
            1,
            neuron=neuron,
            bias_atom=bias_atom_e,
            resnet_dt=resnet_dt,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            activation_function=activation_function,
            precision=precision,
            mixed_types=mixed_types,
            seed=seed,
            type_map=type_map,
            default_fparam=default_fparam,
            bias_out=bias_out,
            **kwargs,
        )

    def input_projection(self, index: int) -> NativeLayer:
        """Return the first gated projection or the direct linear readout."""
        net = self.nets[index]
        return net.hidden_layers[0] if net.hidden_layers else net.output_layer

    def _make_networks(
        self,
        in_dim: int,
        net_dim_out: int,
        seed: int | list[int] | None,
        *,
        bias_out: bool,
    ) -> SeZMNetworkCollection:
        net_cls = self._network_collection.NETWORK_TYPE_MAP["sezm_fitting_network"]
        return self._network_collection(
            1 if not self.mixed_types else 0,
            self.ntypes,
            network_type="sezm_fitting_network",
            networks=[
                net_cls(
                    in_dim,
                    net_dim_out,
                    self.neuron,
                    activation_function=self.activation_function,
                    resnet_dt=self.resnet_dt,
                    precision=self.precision,
                    bias_out=bias_out,
                    seed=child_seed(seed, idx),
                    trainable=self.trainable,
                    descriptor_dim=self.dim_descrpt,
                    dim_case_embd=self.dim_case_embd,
                    case_film_embd=self.case_film_embd,
                    experts=self._expert_counts(),
                )
                for idx in range(1 if self.mixed_types else self.ntypes)
            ],
        )

    @property
    def bias_out(self) -> bool:
        """Whether every output projection includes a bias."""
        return all(net.bias_out for net in self.nets)

    def _element_features(
        self, rows: ElementRows, x: Array
    ) -> tuple[Array, list[NativeLayer]]:
        """Evaluate each element's GLU maps and optional case modulation."""
        xp = array_api_compat.array_namespace(x)
        nets = self.nets
        codes = []
        if self.case_film_embd:
            case = xp_asarray_nodetach(
                xp, self.case_embd, dtype=x.dtype, device=array_api_compat.device(x)
            )
            codes = [(net.case_film, net.case_film(case)) for net in nets]

        def modulate(xx: Array, index: int) -> Array:
            gains, shifts = zip(
                *(film.modulation(code, index) for film, code in codes), strict=True
            )
            return (
                xx
                + xx * rows.select(gains)[:, None, :]
                + rows.select(shifts)[:, None, :]
            )

        if codes:
            x = xp.concat(
                [modulate(x[..., : self.dim_descrpt], 0), x[..., self.dim_descrpt :]],
                axis=-1,
            )
        act = get_activation_fn(self.activation_function)
        for index, width in enumerate(self.neuron):
            y = rows.project(x, [net.hidden_layers[index] for net in nets])
            x = y[..., :width] * act(y[..., width:])
            if codes:
                x = modulate(x, index + 1)
        return x, [net.output_layer for net in nets]

    def _case_args(self) -> tuple[Array, ...]:
        return (self.case_embd,) if self.case_film_embd else ()

    def fold_case_embedding(self) -> None:
        """Absorb a deployed case into the GLU affine maps."""
        if not self.dim_case_embd:
            return
        self.nets.fold_case_embedding(self.case_embd)
        self.case_film_embd = False
        self.dim_case_embd = 0
        set_buffer(self, "case_embd", None)

    @classmethod
    def deserialize(cls, data: dict) -> "SeZMEnergyFittingNet":
        data = data.copy()
        data.pop("var_name")
        data.pop("dim_out")
        data["nets"] = _with_default_trainable(
            data["nets"], data.get("trainable", True)
        )
        return super().deserialize(data)

    def serialize(self) -> dict:
        """Serialize the fitting to dict."""
        return {
            **super().serialize(),
            "type": "sezm_ener",
            "case_film_embd": self.case_film_embd,
        }
