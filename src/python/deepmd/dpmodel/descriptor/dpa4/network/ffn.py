# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Equivariant feed-forward layers for DPA4/SeZM.

This module defines the full SO(3)-equivariant feed-forward network used
inside SeZM interaction blocks and the descriptor output head.
"""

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
    PRECISION_DICT,
    get_promoted_dtype,
    precision_name,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.gating import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.so3 import (
    SO3Linear,
    mix_degree_channels,
)
from deepmd.dpmodel.descriptor.dpa4.grid.network import (
    S2GridNet,
    SO3GridNet,
    grid_operation,
)
from deepmd.dpmodel.descriptor.dpa4.grid.projection import (
    full_s2_grid_resolution,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    ARRAY_FUNCTIONS,
    DPA4Functions,
)
from deepmd.dpmodel.nn.experts.configuration import (
    expert_counts,
)
from deepmd.dpmodel.nn.experts.linear import (
    ExpertContainer,
    linear_with_experts,
    map_args,
)
from deepmd.dpmodel.nn.layers.network import (
    split_pair,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    collect_module_variables,
    read_layer_record,
    restore_module_variables,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
    xp_contiguous,
    xp_matmul,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )


class EquivariantFFN(ExpertContainer, Module):
    """
    Full equivariant FFN operating on all spherical harmonic degrees.

    The gated path uses two hidden channel groups when ``glu_activation`` is
    enabled. The value and gate groups share an input projection. A scalar
    activation acts on degree zero and gates the higher degrees.

    The grid path instead produces two operands with K * hidden_channels
    channels each, where K is the number of frames. It applies a quadratic
    product, polynomial MLP or scalar-routed product branches on the grid.
    A separate scalar path contributes to the l=0, k=0 coefficient before
    the final SO(3) projection.

    With ``experts`` every learnable map of the network (the two SO3 linear
    maps and the maps inside the nonlinearity) is an expert map (see
    :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`): the route
    passed to :meth:`call` gives every row the increment of the task, the
    increment of its element and the coefficients of the routed experts, so
    every condition selects a complete set of network weights. The network is
    one unit of the route: its rows enter the layout of the route once and
    every map works on that layout.

    A frozen network with a scalar-routed branch grid path composes the branch
    input projections into the first SO3 linear map (see
    :meth:`prepare_inference_weights`). Training and serialization always
    retain the separate projections.

    Parameters
    ----------
    lmax
        Maximum degree.
    parity
        Preserve inversion parity in grid products.
    channels
        Number of channels per (l, m) coefficient.
    hidden_channels
        Hidden dimension for the FFN.
    kmax
        Maximum Wigner-D frame order (|k|) used by the SO3 Wigner-D FFN grid.
    grid_mlp
        If True, select the polynomial grid MLP operation when the
        block-internal FFN grid path is enabled.
    grid_branch
        Number of scalar-routed polynomial product branches used when the
        block-internal FFN grid path is enabled. ``0`` disables this branch
        mixer. Positive values take precedence over ``grid_mlp``.
    precision
        Parameter precision.
    s2_activation
        If True, enable the S2 FFN grid path.
    ffn_so3_grid
        If True, enable the SO3 Wigner-D FFN grid path.
    lebedev_quadrature
        If True, use Lebedev quadrature for the S2 projector in this FFN.
    activation_function
        Activation function for l=0 components (e.g., "silu", "tanh", "gelu").
    glu_activation
        If True, use GLU-style gating (e.g., silu -> swiglu, gelu -> geglu).
    mlp_bias
        Enable the scalar SO(3) bias and the coefficient gate bias or the
        scalar_gate bias on any grid.
    experts
        Number of experts and of element increments ``(n_experts, n_elements)``
        of every learnable map; None builds a plain network.
    trainable
        Whether parameters are trainable.
    seed
        Random seed for weight initialization.
    """

    def __init__(
        self,
        *,
        lmax: int,
        parity: bool = False,
        channels: int,
        hidden_channels: int,
        kmax: int = 1,
        grid_mlp: bool = False,
        grid_branch: int = 0,
        s2_activation: bool = False,
        ffn_so3_grid: bool = False,
        lebedev_quadrature: bool = False,
        activation_function: str = "silu",
        glu_activation: bool = True,
        mlp_bias: bool = False,
        precision: str = DEFAULT_PRECISION,
        experts: Sequence[int] | None = None,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.parity = bool(parity)
        self.lmax = int(lmax)
        self.experts = None if experts is None else expert_counts(experts)
        self.channels = int(channels)
        self.hidden_channels = int(hidden_channels)
        self.kmax = int(kmax)
        if self.kmax < 0:
            raise ValueError("`kmax` must be non-negative")
        self.use_grid_mlp = bool(grid_mlp)
        self.grid_branch = int(grid_branch)
        if self.grid_branch < 0:
            raise ValueError("`grid_branch` must be non-negative")
        self.use_grid_branch = self.grid_branch > 0
        self.s2_activation = bool(s2_activation)
        self.ffn_so3_grid = bool(ffn_so3_grid)
        self.lebedev_quadrature = bool(lebedev_quadrature)
        self.activation_function = str(activation_function)
        self.glu_activation = bool(glu_activation)
        self.mlp_bias = bool(mlp_bias)
        self.precision = precision
        self.compute_precision = np.dtype(
            get_promoted_dtype(PRECISION_DICT[precision])
        ).name
        self.grid_n_frames = 2 * self.kmax + 1 if self.ffn_so3_grid else 1

        # === Step 0. Split deterministic seeds at the module top-level ===
        seed_so3_in = child_seed(seed, 0)
        seed_act = child_seed(seed, 1)
        seed_so3_out = child_seed(seed, 2)

        # === First SO3Linear for channel mixing ===
        self.use_grid_net = self.s2_activation or self.ffn_so3_grid
        if self.use_grid_net:
            linear1_out_channels = 2 * self.grid_n_frames * self.hidden_channels
        else:
            linear1_out_channels = (
                2 * self.hidden_channels
                if self.glu_activation
                else self.hidden_channels
            )
        self.so3_linear_1 = linear_with_experts(
            SO3Linear,
            self.experts,
            lmax=self.lmax,
            in_channels=self.channels,
            out_channels=linear1_out_channels,
            n_focus=1,
            precision=self.precision,
            mlp_bias=self.mlp_bias,
            trainable=trainable,
            seed=seed_so3_in,
        )

        # === Equivariant nonlinearity path ===
        if self.use_grid_net:
            op, branches = grid_operation(self.use_grid_mlp, self.grid_branch)
            grid_args = {
                "parity": self.parity,
                "lmax": self.lmax,
                "channels": self.hidden_channels,
                "n_focus": 1,
                "mode": "self",
                "op_type": op,
                "precision": self.compute_precision,
                "layout": "ndfc",
                "grid_branches": branches,
                "mlp_bias": self.mlp_bias,
                "experts": self.experts,
                "trainable": trainable,
                "seed": seed_act,
            }
            if self.ffn_so3_grid:
                self.act = SO3GridNet(kmax=self.kmax, **grid_args)
            else:
                method = "lebedev" if self.lebedev_quadrature else "e3nn"
                self.act = S2GridNet(
                    grid_method=method,
                    grid_resolution_list=full_s2_grid_resolution(
                        self.lmax, method=method
                    ),
                    **grid_args,
                )
        else:
            self.act = GatedActivation(
                lmax=self.lmax,
                channels=self.hidden_channels,
                precision=self.compute_precision,
                activation_function=activation_function,
                mlp_bias=self.mlp_bias,
                layout="ndfc",
                experts=self.experts,
                trainable=trainable,
                seed=seed_act,
            )

        # === Second SO3Linear for channel mixing ===
        # Zero-initialized so residual path starts near-identity.
        self.so3_linear_2 = linear_with_experts(
            SO3Linear,
            self.experts,
            lmax=self.lmax,
            in_channels=self.grid_n_frames * self.hidden_channels,
            out_channels=self.channels,
            n_focus=1,
            precision=self.precision,
            mlp_bias=self.mlp_bias,
            trainable=trainable,
            seed=seed_so3_out,
            init_std=0.0,
        )

        self.trainable = bool(trainable)
        self._clear_folded_weights()

    def _expert_members(self) -> list[str]:
        return list(self._VARIABLE_MODULES)

    def call(
        self, x: Any, route: Any = None, functions: DPA4Functions = ARRAY_FUNCTIONS
    ) -> Any:
        """
        Parameters
        ----------
        x
            Input with shape (N, D, F, C) where D=(lmax+1)^2.
        route
            Route of the rows of ``x`` for this unit (see
            :class:`~deepmd.dpmodel.nn.experts.routing.UnitRoute`), with the
            weights of :meth:`expert_maps`; required with ``experts``.

        Returns
        -------
        Array
            Output with shape (N, D, F, C).
        """
        return self._forward(x, route, scalar_only=False, functions=functions)

    def call_scalar(
        self, x: Any, route: Any = None, functions: DPA4Functions = ARRAY_FUNCTIONS
    ) -> Any:
        """Evaluate the FFN for the ``l=0`` output only.

        Parameters
        ----------
        x : Array
            Input with shape ``(N, D, F, C)``.
        route
            Route of the rows of ``x`` for this unit; required with
            ``experts``.

        Returns
        -------
        Array
            Scalar output with shape ``(N, 1, F, C)``.
        """
        return self._forward(x, route, scalar_only=True, functions=functions)

    def _forward(
        self,
        x: Any,
        route: Any,
        *,
        scalar_only: bool,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Any:
        """Run the network on the rows of its route, for all or the scalar output."""
        if route is not None:
            x = route.enter(x)
        hidden = self._activate_hidden(
            x, route, scalar_only=scalar_only, functions=functions
        )

        # === Step 3. Per-degree output projection ===
        project = self.so3_linear_2.call_scalar if scalar_only else self.so3_linear_2
        out = project(hidden, *map_args(route, -1))
        return out if route is None else route.leave(out)

    def _activate_hidden(
        self,
        x: Any,
        route: Any = None,
        *,
        scalar_only: bool,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Any:
        """Apply the input projection and equivariant nonlinearity."""
        if self._folded_weight is not None and not self.training:
            return self._activate_folded(
                xp_contiguous(x), scalar_only=scalar_only, functions=functions
            )

        # === Step 1. Input up projection ===
        x = self.so3_linear_1(x, *map_args(route, 0))

        # === Step 2. Equivariant nonlinearity ===
        # The maps of the nonlinearity lie between the two projections.
        act_route = None if route is None else route.maps(1, -1)
        if self.use_grid_net:
            x = (
                self.act.call_scalar(x, route=act_route, functions=functions)
                if scalar_only
                else self.act(x, route=act_route, functions=functions)
            )
        elif self.glu_activation:
            x_val, x_gate = split_pair(x)
            x = functions.apply(self.act, x_val, gate=x_gate, route=act_route)
        else:
            x = functions.apply(self.act, x, route=act_route)

        if scalar_only and not self.use_grid_net:
            x = x[:, 0:1, :, :]
        return x

    def prepare_inference_weights(self) -> None:
        """
        Compose the grid-branch input projections into the first SO3 linear map.

        The branch grid net splits the output ``h = W1 x + b1`` of
        ``so3_linear_1`` into the operands ``(u, v)`` and projects each Wigner-D
        frame by the bias-free channel maps ``u P_u`` and ``v P_v`` before the
        grid product. Both maps act on the channel axis only, so per degree
        ``l``

            u P_u = x (W1[l]_u P_u) + b1_u P_u,

        and one degree-wise map with weight ``W1[l]_u P_u`` and ``l = 0`` bias
        ``b1_u P_u`` yields the projected operand directly. The scalar path,
        the scalar gate and the branch router read the unprojected scalar pair
        ``(u, v)[l = 0, k = 0]``; it is kept as a separate ``l = 0`` map whose
        weight is the frame-zero column block of ``W1[0]``. The composition is
        evaluated in float64 and stored in the parameter precision.

        The composed arrays are evaluation-only snapshots of the current
        parameters: they are never serialized, training ignores them, and
        loading variables discards them. Networks without a branch grid path,
        with expert maps, or whose grid net computes in another precision are
        left unchanged.

        Raises
        ------
        RuntimeError
            If the network is in training mode.
        """
        if self.training:
            raise RuntimeError("folded FFN weights require evaluation mode")
        self._clear_folded_weights()
        if not self._has_foldable_input():
            return
        n_frames = self.grid_n_frames
        hidden = self.hidden_channels
        frame_zero = self.act.frame_zero_index
        grid_op = self.act.grid_op

        # === Step 1. Compose each operand block with its branch projection ===
        # Output columns of ``so3_linear_1`` are ordered (operand, frame, channel).
        weight = to_numpy_array(self.so3_linear_1.weight)
        dtype = weight.dtype
        weight = weight.astype(np.float64).reshape(
            self.lmax + 1, self.channels, 2, n_frames, hidden
        )
        proj = np.stack(
            [
                to_numpy_array(grid_op.left_proj.weight),
                to_numpy_array(grid_op.right_proj.weight),
            ]
        ).astype(np.float64)  # (2, C, n_branches * C)
        # Each (degree, frame, operand) batch multiplies all input channels
        # by one projection. The folded columns retain operand-major order.
        folded = (weight.swapaxes(1, 3) @ proj).swapaxes(1, 3)
        folded = folded.astype(dtype, order="C").reshape(
            self.lmax + 1, self.channels, 1, -1
        )
        set_buffer(self, "_folded_weight", folded, persistent=False)
        # === Step 2. Keep the unprojected scalar pair as an l=0 map ===
        scalar_weight = (
            weight[0, :, :, frame_zero, :]
            .reshape(self.channels, 2 * hidden)
            .astype(dtype)
        )
        set_buffer(self, "_folded_scalar_weight", scalar_weight, persistent=False)
        if self.mlp_bias:
            bias = (
                to_numpy_array(self.so3_linear_1.bias)
                .astype(np.float64)
                .reshape(2, n_frames, hidden)
            )
            folded_bias = (bias @ proj).reshape(-1).astype(dtype)
            scalar_bias = bias[:, frame_zero, :].reshape(-1).astype(dtype)
            set_buffer(self, "_folded_bias", folded_bias, persistent=False)
            set_buffer(self, "_folded_scalar_bias", scalar_bias, persistent=False)

    def _has_foldable_input(self) -> bool:
        """Whether the branch input projections compose with ``so3_linear_1``."""
        return (
            type(self.so3_linear_1) is SO3Linear
            and self.use_grid_net
            and self.use_grid_branch
            and self.experts is None
            and np.dtype(PRECISION_DICT[self.precision])
            == np.dtype(self.compute_precision)
        )

    def _clear_folded_weights(self) -> None:
        """Discard the evaluation-only composed input maps."""
        set_buffer(self, "_folded_weight", None, persistent=False)
        set_buffer(self, "_folded_bias", None, persistent=False)
        set_buffer(self, "_folded_scalar_weight", None, persistent=False)
        set_buffer(self, "_folded_scalar_bias", None, persistent=False)

    def _activate_folded(
        self, x: Any, *, scalar_only: bool, functions: DPA4Functions = ARRAY_FUNCTIONS
    ) -> Any:
        """Evaluate the branch grid nonlinearity through the composed input map.

        Parameters
        ----------
        x : Array
            Input with shape ``(N, D, 1, C)``.
        scalar_only : bool
            Return only the ``l = 0`` hidden coefficient.

        Returns
        -------
        Array
            Hidden features with shape ``(N, D, 1, n_frames * H)``, or
            ``(N, 1, 1, n_frames * H)`` when ``scalar_only``.
        """
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        # === Step 1. Projected operands from the composed degree-wise map ===
        # (L+1, C, 1, 2*K*B*H) -> (D, C, 1, 2*K*B*H), as in ``SO3Linear``.
        weight = xp_asarray_nodetach(xp, self._folded_weight[...], device=device)
        expand_index = xp_asarray_nodetach(
            xp, self.so3_linear_1.expand_index, device=device
        )
        bias = None
        if self.mlp_bias:
            bias = xp_asarray_nodetach(xp, self._folded_bias[...], device=device)
            bias = xp.reshape(bias, (1, weight.shape[-1]))
        hidden = mix_degree_channels(x, weight, bias, expand_index)
        # The degree-batched product leaves both operands strided. One stacked
        # copy writes each of them contiguously for the fused grid product.
        split = hidden.shape[-1] // 2
        operands = xp.stack([hidden[..., :split], hidden[..., split:]], axis=0)
        # === Step 2. Unprojected scalar pair (N, 1, 2*H) ===
        # A two-dimensional (N, C) operand runs as one GEMM; the (N, 1, C)
        # batch of single rows would run as a batched matrix-vector product.
        n_rows = x.shape[0]
        scalar_pair = xp_matmul(
            xp.reshape(x[:, 0, :, :], (n_rows, self.channels)),
            xp_asarray_nodetach(xp, self._folded_scalar_weight[...], device=device),
        )
        if self.mlp_bias:
            scalar_pair = scalar_pair + xp_asarray_nodetach(
                xp, self._folded_scalar_bias[...], device=device
            )
        # === Step 3. Grid branch product on the projected operands ===
        scalar_pair = xp.reshape(scalar_pair, (n_rows, 1, 2 * self.hidden_channels))
        scalar_pair = xp_contiguous(scalar_pair)
        return self.act.call_projected(
            operands[0],
            operands[1],
            scalar_pair,
            scalar_only=scalar_only,
            functions=functions,
        )

    _VARIABLE_MODULES = ("so3_linear_1", "act", "so3_linear_2")

    def _variables(self) -> dict[str, Any]:
        """Variables keyed by PyTorch state-dict names."""
        return collect_module_variables(self, self._VARIABLE_MODULES)

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Load variables keyed by PyTorch state-dict names."""
        restore_module_variables(self, variables, self._VARIABLE_MODULES)
        self._clear_folded_weights()

    def serialize(self) -> dict[str, Any]:
        """Serialize the EquivariantFFN to a dict."""
        return {
            "@class": "EquivariantFFN",
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "parity": self.parity,
                "channels": self.channels,
                "hidden_channels": self.hidden_channels,
                "kmax": self.kmax,
                "grid_mlp": self.use_grid_mlp,
                "grid_branch": self.grid_branch,
                "precision": precision_name(self.precision),
                "s2_activation": self.s2_activation,
                "ffn_so3_grid": self.ffn_so3_grid,
                "lebedev_quadrature": self.lebedev_quadrature,
                "activation_function": self.activation_function,
                "glu_activation": self.glu_activation,
                "mlp_bias": self.mlp_bias,
                "experts": self.experts,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> EquivariantFFN:
        """Deserialize an EquivariantFFN from a dict."""
        config, variables = read_layer_record(data, "EquivariantFFN")
        config = {**config, "precision": str(config["precision"])}
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def _clear_inference_weights(self) -> None:
        """Discard projections composed from the input and branch weights."""
        super()._clear_inference_weights()
        if self._folded_weight is not None:
            self._clear_folded_weights()
