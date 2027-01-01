# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bias-free SwiGLU multilayer perceptrons for DPA4C."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
    SwiGLU,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)


class SwiGLUMLP(torch.nn.Module):
    """Apply bias-free SwiGLU hidden layers and a linear output projection.

    For hidden width ``H``, each hidden affine map produces ``2H`` channels.
    :class:`SwiGLU` splits them into equal gate and value branches and returns
    ``SiLU(gate) * value`` with width ``H``. The final layer is linear.

    Parameters
    ----------
    mlp_layers
        Layer widths including input, hidden, and output dimensions.
    output_scale
        Fixed multiplier applied to the final output.
    precision
        Parameter precision.
    trainable
        Whether the linear weights are trainable.
    seed
        Random seed.
    """

    def __init__(
        self,
        mlp_layers: list[int],
        *,
        output_scale: float = 1.0,
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        if len(mlp_layers) < 2:
            raise ValueError("`mlp_layers` must contain input and output widths")
        if any(width <= 0 for width in mlp_layers):
            raise ValueError(f"`mlp_layers` must be positive, got {mlp_layers}")
        self.mlp_layers = [int(width) for width in mlp_layers]
        self.output_scale = float(output_scale)
        self.precision = str(precision)
        self.trainable = bool(trainable)

        self.layers = torch.nn.ModuleList()
        for index, (width_in, width_out) in enumerate(
            zip(self.mlp_layers[:-1], self.mlp_layers[1:], strict=True)
        ):
            is_output = index == len(self.mlp_layers) - 2
            self.layers.append(
                NativeLayer(
                    width_in,
                    width_out if is_output else 2 * width_out,
                    bias=False,
                    precision=self.precision,
                    seed=child_seed(seed, index),
                    trainable=self.trainable,
                )
            )
        self.activation = SwiGLU()

    def forward(self, inputs: Any) -> Any:
        """Evaluate the SwiGLU MLP.

        Parameters
        ----------
        inputs
            Input with shape ``(..., mlp_layers[0])``.

        Returns
        -------
        Any
            Output with shape ``(..., mlp_layers[-1])``.
        """
        return self.call_output(self.call_hidden(inputs))

    def call_hidden(self, inputs: Any) -> Any:
        """Evaluate every hidden layer and return the latent state.

        The latent state is exposed separately so that several output heads
        can branch off one trunk evaluation.

        Parameters
        ----------
        inputs
            Input with shape ``(..., mlp_layers[0])``.

        Returns
        -------
        Any
            Activated latent state with shape ``(..., mlp_layers[-2])``.
        """
        if len(self.layers) == 1:
            return inputs
        return self.call_hidden_from_affine(self.call_hidden_affine(inputs))

    def call_hidden_affine(self, inputs: Any) -> Any:
        """Apply the first hidden affine map without its activation.

        The affine map is linear and bias free, so an additive shift of the
        input appears here as an additive shift of the pre-activation. A
        caller that evaluates the same trunk under several such shifts can
        therefore share this projection and add each shift afterwards,
        instead of duplicating the input over the shift axis.

        Parameters
        ----------
        inputs
            Input with shape ``(..., mlp_layers[0])``.

        Returns
        -------
        Any
            Pre-activation with shape ``(..., 2 * mlp_layers[1])``.
        """
        if len(self.layers) == 1:
            raise ValueError("A hidden affine projection requires a hidden layer.")
        return self.layers[0](inputs)

    def call_hidden_from_affine(self, pre_activation: Any) -> Any:
        """Complete all hidden layers from the first hidden affine pre-activation.

        Parameters
        ----------
        pre_activation
            Pre-activation with shape ``(..., 2 * mlp_layers[1])``, as
            returned by :meth:`call_hidden_affine`.

        Returns
        -------
        Any
            Final activated latent state with shape ``(..., mlp_layers[-2])``.
        """
        if len(self.layers) == 1:
            raise ValueError("A hidden pre-activation requires a hidden layer.")
        output = self.activation(pre_activation)
        for layer in self.layers[1:-1]:
            output = self.activation(layer(output))
        return output

    def call_output(self, hidden: Any) -> Any:
        """Apply the final scaled linear projection to a latent state.

        Parameters
        ----------
        hidden
            Latent state with shape ``(..., mlp_layers[-2])``, as returned by
            :meth:`call_hidden`.

        Returns
        -------
        Any
            Output with shape ``(..., mlp_layers[-1])``.
        """
        return self.layers[-1](hidden) * self.output_scale

    def _parameter_slots(self) -> dict[str, NativeLayer]:
        """Map checkpoint matrix names to the configured linear layers."""
        return {f"{index}.matrix": layer for index, layer in enumerate(self.layers)}

    def serialize(self) -> dict[str, Any]:
        """Serialize the MLP configuration and linear weights."""
        return {
            "@class": "SwiGLUMLP",
            "@version": 1,
            "mlp_layers": self.mlp_layers.copy(),
            "output_scale": self.output_scale,
            "precision": precision_name(self.precision),
            "trainable": self.trainable,
            "@variables": {
                key: to_numpy_array(layer.w)
                for key, layer in self._parameter_slots().items()
            },
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SwiGLUMLP:
        """Deserialize a :class:`SwiGLUMLP`."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        if data.pop("@class") != "SwiGLUMLP":
            raise ValueError("Invalid serialized class for SwiGLUMLP")
        variables = data.pop("@variables")
        obj = cls(**data)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        slots = self._parameter_slots()
        if variables.keys() != slots.keys():
            raise ValueError(
                "Invalid parameters for SwiGLUMLP: "
                f"missing {sorted(slots.keys() - variables.keys())}, "
                f"unexpected {sorted(variables.keys() - slots.keys())}."
            )
        dtype = PRECISION_DICT[self.precision]
        for key, layer in slots.items():
            matrix = np.asarray(variables[key], dtype=dtype)
            if matrix.shape != layer.w.shape:
                raise ValueError(
                    f"Invalid shape for SwiGLUMLP.{key}: "
                    f"expected {layer.w.shape}, got {matrix.shape}."
                )
            layer.set_weight("w", matrix)


def deserialize_projection(target: Any, record: dict | None, name: str) -> Any:
    """Require the restored projection to implement the configured map."""
    if target is None and record is None:
        return None
    if target is None or not isinstance(record, dict):
        raise ValueError(f"Unexpected or missing projection for {name}.")
    loaded = type(target).deserialize(record)
    if isinstance(target, SwiGLUMLP):
        if (
            loaded.mlp_layers != target.mlp_layers
            or loaded.output_scale != target.output_scale
        ):
            raise ValueError(f"Invalid mlp_layers or output scale for {name}.")
        return loaded
    if loaded.w.shape != target.w.shape:
        raise ValueError(
            f"Invalid shape for {name}.w: expected {target.w.shape}, got {loaded.w.shape}."
        )
    if (loaded.b is None) != (target.b is None):
        raise ValueError(f"Invalid bias for {name}.")
    if (
        loaded.activation_function != target.activation_function
        or loaded.resnet != target.resnet
        or (loaded.idt is None) != (target.idt is None)
    ):
        raise ValueError(f"Invalid activation, residual or timestep for {name}.")
    return loaded
