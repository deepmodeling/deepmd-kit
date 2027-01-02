# SPDX-License-Identifier: LGPL-3.0-or-later
"""Coefficient-space gates for full and order-truncated DPA4 features."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    build_m_major_l_index,
    expand_degree_axis,
    map_degree_idx,
    resolve_mmax,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.so3 import (
    FocusLinear,
)
from deepmd.dpmodel.nn.experts.configuration import (
    expert_counts,
)
from deepmd.dpmodel.nn.experts.linear import (
    ExpertContainer,
    linear_with_experts,
)
from deepmd.dpmodel.nn.layers.activation import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    Identity,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    check_layout,
    collect_module_variables,
    read_layer_record,
    restore_module_variables,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_sigmoid,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )


class GatedActivation(ExpertContainer, Module):
    """
    Gate spherical coefficients with scalar features.

    The scalar output is the configured activation of the scalar input,
    or its product with the scalar value when a separate gate is provided.
    For each higher degree and channel, all retained orders share a sigmoid
    gate derived from the scalar input or the separate scalar gate.

    Full degree blocks preserve SO(3) equivariance. The truncated m-major
    layout retains SO(2) equivariance about the local axis.

    Parameters
    ----------
    lmax
        Maximum spherical harmonic degree.
    mmax
        Maximum order (|m|) for the m-major reduced layout. If None, use the full
        packed layout with D=(lmax+1)^2.
    channels
        Number of channels per focus stream.
    n_focus
        Number of focus streams.
    precision
        Internal compute precision used by the gate projection and sigmoid path.
    activation_function
        Activation function for l=0 components (e.g., "silu", "tanh", "gelu").
    mlp_bias
        Whether to use bias in the gate linear layer.
    layout
        Tensor layout convention. ``"nfdc"`` means input shape (N, F, D, C);
        ``"ndfc"`` means input shape (N, D, F, C); ``"fndc"`` means input shape
        (F, N, D, C), the focus-major layout used by the SO(2) mixing stack.
    experts
        Number of experts and of element increments ``(n_experts, n_elements)``
        of the gate projection (see
        :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`); None
        keeps the plain projection.
    trainable
        Whether parameters are trainable.
    seed
        Random seed for weight initialization.
    """

    def __init__(
        self,
        *,
        lmax: int,
        mmax: int | None = None,
        channels: int,
        n_focus: int = 1,
        precision: str = DEFAULT_PRECISION,
        activation_function: str = "silu",
        mlp_bias: bool = False,
        layout: str = "nfdc",
        experts: Sequence[int] | None = None,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.experts = None if experts is None else expert_counts(experts)
        self.mmax = None if mmax is None else resolve_mmax(self.lmax, mmax)
        self.channels = int(channels)
        self.n_focus = int(n_focus)
        self.precision = precision
        self.mlp_bias = bool(mlp_bias)
        self.layout = str(layout).lower()
        if self.layout not in {"nfdc", "ndfc", "fndc"}:
            raise ValueError("`layout` must be one of 'nfdc', 'ndfc', or 'fndc'")

        self.activation_function = str(activation_function)
        self.scalar_act = get_activation_fn(activation_function)

        # Store the degree map to validate coefficient order in portable records.
        if self.lmax > 0:
            if self.mmax is None:
                expand_index = map_degree_idx(self.lmax)[1:] - 1
            else:
                degree_index = build_m_major_l_index(self.lmax, self.mmax)
                expand_index = degree_index[1:] - 1
            self.gate_linear: Module = linear_with_experts(
                FocusLinear,
                self.experts,
                in_channels=self.channels,
                out_channels=self.lmax * self.channels,
                n_focus=self.n_focus,
                precision=self.precision,
                bias=self.mlp_bias,
                seed=child_seed(seed, 1),
                init_std=0.01,
                trainable=trainable,
            )
        else:
            expand_index = np.zeros(0, dtype=np.int64)
            self.gate_linear = Identity()
        set_buffer(self, "expand_index", expand_index)

        self.trainable = bool(trainable)

    def _expert_members(self) -> list[str]:
        return ["gate_linear"] if self.lmax > 0 else []

    def call(self, x: Any, gate: Any = None, route: Any = None) -> Any:
        """
        Parameters
        ----------
        x
            Value features. Shape is (N, F, D, C) when ``layout='nfdc'``,
            (N, D, F, C) when ``layout='ndfc'``, or (F, N, D, C) when
            ``layout='fndc'``.
        gate
            Optional gate features with the same layout as ``x``.
        route
            The expert FFN supplies row weights for its ``ndfc`` projection.
            The focus-major SO(2) stack uses a shared projection.

        Returns
        -------
        Array
            Gated features with the same layout as ``x``.
        """
        xp = array_api_compat.array_namespace(x)
        # The coefficient axis follows the node axis in ndfc and the
        # node-focus pair in nfdc and fndc.
        coefficient_axis = 1 if self.layout == "ndfc" else 2
        prefix = (slice(None),) * coefficient_axis
        l0 = (*prefix, slice(0, 1), ...)
        scalar = (*prefix, 0, ...)
        rest_idx = (*prefix, slice(1, None), ...)
        if gate is None:
            source = x[scalar]
            x0 = self.scalar_act(x[l0])
        else:
            source = gate[scalar]
            x0 = x[l0] * self.scalar_act(gate[l0])
        if self.lmax == 0:
            return x0

        input_dtype = source.dtype
        source = xp.astype(source, get_xp_precision(xp, self.precision), copy=False)
        if self.layout == "fndc":
            source = xp.permute_dims(source, (1, 0, 2))
        gate_logits = (
            self.gate_linear(source)
            if route is None
            else self.gate_linear(source, route.map(0))
        )
        if self.layout == "fndc":
            gate_logits = xp.permute_dims(gate_logits, (1, 0, 2))
        nonscalars = self._gate_nonscalars(x[rest_idx], gate_logits, input_dtype)
        return xp.concat([x0, nonscalars], axis=coefficient_axis)

    def _gate_nonscalars(self, values: Any, logits: Any, dtype: Any) -> Any:
        """Apply per-degree sigmoid gates in their prescribed storage dtype."""
        xp = array_api_compat.array_namespace(values)
        gates = self._expand_gates(xp.astype(xp_sigmoid(logits), dtype, copy=False))
        return values * gates

    def _expand_gates(self, gating_scalars: Any) -> Any:
        """Broadcast per-degree gates into the nonscalar coefficient layout."""
        xp = array_api_compat.array_namespace(gating_scalars)
        gating_scalars = xp.reshape(
            gating_scalars,
            (*gating_scalars.shape[:2], self.lmax, self.channels),
        )
        gates = expand_degree_axis(
            gating_scalars, self.lmax, self.mmax, axis=2, scalar=False
        )
        if self.layout == "ndfc":
            gates = xp.permute_dims(gates, (0, 2, 1, 3))
        return gates

    def _variables(self) -> dict[str, np.ndarray]:
        variables = {"expand_index": to_numpy_array(self.expand_index)}
        if self.lmax > 0:
            variables.update(collect_module_variables(self, ("gate_linear",)))
        return variables

    def serialize(self) -> dict[str, Any]:
        return {
            "@class": "GatedActivation",
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "mmax": self.mmax,
                "channels": self.channels,
                "n_focus": self.n_focus,
                "precision": precision_name(self.precision),
                "activation_function": self.activation_function,
                "mlp_bias": self.mlp_bias,
                "layout": self.layout,
                "experts": self.experts,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> GatedActivation:
        config, variables = read_layer_record(data, "GatedActivation")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        check_layout(self, variables, "expand_index")
        if self.lmax > 0:
            restore_module_variables(self, variables, ("gate_linear",))
