# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial channel projections for DPA4 convolutions."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.norm import (
    RMSNorm,
)
from deepmd.dpmodel.nn.layers.activation import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    read_weight,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import numpy as np


class _ScalarActivation(torch.nn.Module):
    """Traceable scalar activation at a fixed position in the radial network."""

    def __init__(self, activation_function: str) -> None:
        super().__init__()
        self.activation_function = activation_function

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return get_activation_fn(self.activation_function)(x)


class RadialMLP(Module):
    """
    Radial MLP with optional channel RMSNorm and configurable activation.

    Parameters
    ----------
    mlp_layers : list[int]
        Layer sizes including input and output dimensions.
        E.g., [in_dim, hidden1, hidden2, out_dim].
    activation_function : str
        Activation function name (e.g., "silu", "tanh", "gelu").
    precision : str
        Floating point precision for the linear layers.
    trainable : bool
        Whether the parameters are trainable.
    radial_norm : bool
        Whether to insert a channel RMSNorm in each hidden layer.

    Architecture
    ------------
    ``radial_norm=True``  : Linear → RMSNorm → Activation for each hidden layer.
    ``radial_norm=False`` : Linear → Activation for each hidden layer.
    The final layer is always a plain Linear (no norm, no activation).

    Notes
    -----
    With zero-preserving activations, bias-free layers keep padded edges at
    zero. When the input includes a cutoff envelope, RMS normalization can
    offset its decay until the mean square of the features approaches ``eps``.
    Set ``radial_norm=False`` to omit this normalization.
    """

    def __init__(
        self,
        mlp_layers: list[int],
        *,
        activation_function: str = "silu",
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        radial_norm: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        if len(mlp_layers) < 2:
            raise ValueError("`mlp_layers` must have at least 2 elements")
        self.mlp_layers = list(mlp_layers)
        self.activation_function = str(activation_function)
        self.precision = precision
        self.trainable = bool(trainable)
        self.radial_norm = bool(radial_norm)

        modules: list[Any] = []
        n_layers = len(mlp_layers)
        for i in range(n_layers - 1):
            linear = NativeLayer(
                mlp_layers[i],
                mlp_layers[i + 1],
                bias=False,
                activation_function=None,
                precision=self.precision,
                seed=child_seed(seed, i),
                trainable=trainable,
            )
            modules.append(linear)
            if i == n_layers - 2:
                break
            if self.radial_norm:
                modules.append(
                    RMSNorm(
                        channels=mlp_layers[i + 1],
                        precision=self.precision,
                        trainable=trainable,
                    )
                )
            modules.append(_ScalarActivation(self.activation_function))

        self.net = ModuleList(modules)

    def call(self, x: Any) -> Any:
        """
        Forward pass.

        Parameters
        ----------
        x : Array
            Input array with shape (..., mlp_layers[0]).

        Returns
        -------
        Array
            Output array with shape (..., mlp_layers[-1]).
        """
        for layer in self.net:
            x = layer(x)
        return x

    def _parameter_slots(self) -> Iterator[tuple[str, NativeLayer | RMSNorm, str]]:
        """Yield checkpoint names and their owning layer attributes."""
        for index, layer in enumerate(self.net):
            if isinstance(layer, NativeLayer):
                yield f"{index}.matrix", layer, "w"
            elif isinstance(layer, RMSNorm):
                yield f"{index}.adam_scale", layer, "adam_scale"

    def _variables(self) -> dict[str, np.ndarray]:
        return {
            key: to_numpy_array(getattr(layer, attr))
            for key, layer, attr in self._parameter_slots()
        }

    def serialize(self) -> dict[str, Any]:
        """Serialize the RadialMLP to a dict."""
        return {
            "@class": "RadialMLP",
            "@version": 1,
            "mlp_layers": self.mlp_layers.copy(),
            "activation_function": self.activation_function,
            "dtype": precision_name(self.precision),
            "trainable": self.trainable,
            "radial_norm": self.radial_norm,
            "@variables": self._variables(),
        }

    def _load_variables(self, variables: dict[str, Any]) -> None:
        for key, layer, attr in self._parameter_slots():
            if variables.get(key) is None:
                raise ValueError(f"Missing RadialMLP parameter `{key}`.")
            layer._load_variables(
                {attr: read_weight(variables, key, getattr(layer, attr))}
            )

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> RadialMLP:
        """Deserialize a RadialMLP from a dict."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "RadialMLP":
            raise ValueError(f"Invalid class for RadialMLP: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        variables = data.pop("@variables")
        data["precision"] = data.pop("dtype")
        obj = cls(**data)
        obj._load_variables(variables)
        return obj
