# SPDX-License-Identifier: LGPL-3.0-or-later
"""
SO(3)-equivariant linear layers for DPA4/SeZM.

This module defines the channel-only and focus-aware linear maps used by SeZM
SO(3) feature transformations, and their expert variants of a mixture of
experts (MoE).
"""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Self,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    map_degree_idx,
)
from deepmd.dpmodel.nn.experts.linear import (
    ExpertWeights,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    check_layout,
    restore_weights,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
    xp_einsum,
    xp_matmul,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch


def init_trunc_normal_fan_in_out(
    weight: np.ndarray,
    seed: int | list[int] | None,
    scale: float = 1.0,
) -> None:
    """Initialize weight with truncated normal distribution.

    Uses Xavier-like variance scaling: std = scale / sqrt(fan_in + fan_out).
    Truncation at +/-3*std prevents extreme outliers.

    Parameters
    ----------
    weight : np.ndarray
        Weight matrix with shape (in_features, out_features).
    seed : int | list[int] | None
        Random seed for reproducibility.
    scale : float, default=1.0
        Multiplicative scale factor in the standard deviation numerator.
    """
    if weight.ndim != 2:
        raise ValueError("`weight` must be a 2D tensor")
    if scale <= 0:
        raise ValueError("`scale` must be positive")
    fan_in, fan_out = weight.shape
    std = float(scale) / math.sqrt(fan_in + fan_out)
    rng = np.random.default_rng(seed)
    # Rejection sampling reproduces the truncated normal on [-3*std, 3*std].
    values = rng.normal(0.0, std, size=weight.shape)
    out_of_bounds = np.abs(values) > 3.0 * std
    while out_of_bounds.any():
        values[out_of_bounds] = rng.normal(
            0.0, std, size=int(np.count_nonzero(out_of_bounds))
        )
        out_of_bounds = np.abs(values) > 3.0 * std
    weight[...] = values.astype(weight.dtype, copy=False)


def _channel_weight(
    shape: tuple[int, int],
    seed: int | list[int] | None,
    init_std: float | None,
) -> np.ndarray:
    """Initialize a channel projection with the requested fan-in or scale."""
    rng = np.random.default_rng(seed)
    if init_std is not None:
        return rng.normal(0.0, float(init_std), size=shape)
    bound = 1.0 / math.sqrt(shape[0])
    return rng.uniform(-bound, bound, size=shape)


def mix_degree_channels(x: Any, weight: Any, bias: Any, expand_index: Any) -> Any:
    """Mix channels independently at each packed spherical coefficient.

    Parameters
    ----------
    x
        Features with shape (N, D, F, Cin).
    weight
        Degree-wise channel maps with shape (L, Cin, F, Cout).
    bias
        Scalar bias with shape (F, Cout), or None.
    expand_index
        Degree of each packed coefficient with shape (D,).

    Returns
    -------
    Array
        Mixed features with shape (N, D, F, Cout).
    """
    xp = array_api_compat.array_namespace(x)
    expanded = xp.take(weight, expand_index, axis=0)
    out = xp_einsum("ndfi,difo->ndfo", x, expanded)
    if bias is None:
        return out
    scalar = xp.astype(out[:, :1, :, :] + bias[None, None, ...], out.dtype)
    return xp.concat([scalar, out[:, 1:, :, :]], axis=1)


class _AffineMap(Module):
    """Shared affine state with focus folded into the output axis."""

    _record_name: ClassVar[str]
    _dimensions: ClassVar[tuple[str, ...]]
    _bias_key: ClassVar[str] = "bias"
    precision: str
    trainable: bool

    def _init_affine(self, weight: np.ndarray, use_bias: bool) -> None:
        prec = PRECISION_DICT[self.precision.lower()]
        bias = np.zeros(weight.shape[-1], dtype=prec) if use_bias else None
        weight = np.asarray(weight, dtype=prec)
        set_parameter(self, "weight", weight, trainable=self.trainable)
        set_parameter(self, "bias", bias, trainable=self.trainable)

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        names = ("weight", "bias") if self.bias is not None else ("weight",)
        restore_weights(self, variables, *names)

    def serialize(self) -> dict[str, Any]:
        """Store the base affine map without expert contributions."""
        variables = {"weight": to_numpy_array(self.weight)}
        if self.bias is not None:
            variables["bias"] = to_numpy_array(self.bias)
        return {
            "@class": self._record_name,
            "@version": 1,
            "config": {
                **{name: getattr(self, name) for name in self._dimensions},
                "precision": precision_name(self.precision),
                self._bias_key: self.bias is not None,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": variables,
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> Self:
        """Restore the configured affine map and its parameters."""
        name = data["@class"]
        if name != cls._record_name:
            raise ValueError(f"Invalid class for {cls._record_name}: {name}")
        check_version_compatibility(int(data["@version"]), 1, 1)
        obj = cls(**data["config"])
        obj._load_variables(data["@variables"])
        return obj

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.bias is not None:
            yield self.bias, "adam"
        if isinstance(self, ExpertWeights):
            if self.element_bias is not None:
                yield self.element_bias, "adam"
            if self.expert_bias is not None:
                yield self.expert_bias, "adam"


class FocusLinear(_AffineMap):
    """
    Per-focus linear projection on the last feature axis.

    Notes
    -----
    Parameters are stored in (in, out) convention to match Muon's rectangular
    correction assumption (rows=fan_in, cols=fan_out):
    - weight: (in_channels, n_focus * out_channels)
    - bias: (n_focus * out_channels,)

    Parameters
    ----------
    in_channels
        Input feature dimension.
    out_channels
        Output feature dimension.
    n_focus
        Number of focus streams.
    precision
        Parameter precision.
    bias
        Whether to use bias.
    trainable
        Whether parameters are trainable.
    seed
        Random seed for initialization.
    init_std
        If given, use normal(0, init_std) instead of default uniform init.
        Useful for gate projections where small initial logits are desired.
    """

    _record_name = "FocusLinear"
    _dimensions = ("in_channels", "out_channels", "n_focus")
    expert_cls: ClassVar[type[ExpertFocusLinear]]

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        n_focus: int,
        precision: str = DEFAULT_PRECISION,
        bias: bool = True,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        init_std: float | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.n_focus = int(n_focus)
        self.precision = precision
        self.trainable = bool(trainable)
        self.use_bias = bool(bias)
        shape = (self.in_channels, self.n_focus * self.out_channels)
        weight = _channel_weight(shape, seed, init_std)
        self._init_affine(weight, self.use_bias)

    def call(self, x: Any) -> Any:
        """
        Parameters
        ----------
        x
            Input array with shape (B, F, Cin).

        Returns
        -------
        Array
            Projected array with shape (B, F, Cout).
        """
        xp = array_api_compat.array_namespace(x)
        weight = xp_asarray_nodetach(
            xp, self.weight[...], device=array_api_compat.device(x)
        )
        weight = xp.reshape(weight, (self.in_channels, self.n_focus, self.out_channels))
        # F independent (B, Cin) x (Cin, Cout) GEMMs. Expressed as a
        # contraction rather than as a permute / matmul / permute chain so the
        # backend picks the execution order: the chain forces a batched matmul
        # over F with transposing copies, while the contraction can become a
        # single GEMM on a reshaped operand or fuse into its neighbours.
        out = xp_einsum("bfi,ifo->bfo", x, weight)  # (B, F, Cout)
        if self.use_bias:
            bias = xp_asarray_nodetach(
                xp, self.bias[...], device=array_api_compat.device(x)
            )
            bias = xp.reshape(bias, (self.n_focus, self.out_channels))
            out = out + bias[None, ...]
        return out


class ChannelLinear(_AffineMap):
    """
    Channel-only linear projection on the last feature axis.

    Notes
    -----
    Parameters are stored in (in, out) convention to match Muon's rectangular
    correction assumption (rows=fan_in, cols=fan_out):
    - weight: (in_channels, out_channels)
    - bias: (out_channels,)

    Parameters
    ----------
    in_channels
        Input feature dimension.
    out_channels
        Output feature dimension.
    precision
        Parameter precision.
    bias
        Whether to use bias.
    trainable
        Whether parameters are trainable.
    seed
        Random seed for initialization.
    init_std
        If given, use normal(0, init_std) instead of default uniform init.
        Useful for gate projections where small initial logits are desired.
    """

    _record_name = "ChannelLinear"
    _dimensions = ("in_channels", "out_channels")
    expert_cls: ClassVar[type[ExpertChannelLinear]]

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        precision: str = DEFAULT_PRECISION,
        bias: bool = True,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        init_std: float | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.precision = precision
        self.trainable = bool(trainable)
        self.use_bias = bool(bias)
        shape = (self.in_channels, self.out_channels)
        weight = _channel_weight(shape, seed, init_std)
        self._init_affine(weight, self.use_bias)

    def call(self, x: Any) -> Any:
        """
        Parameters
        ----------
        x
            Input array with shape ``(..., C_in)``.

        Returns
        -------
        Array
            Projected array with shape ``(..., C_out)``.
        """
        xp = array_api_compat.array_namespace(x)
        # einsum "...i,io->...o" is a plain matmul on the last axis
        device = array_api_compat.device(x)
        out = xp_matmul(x, xp_asarray_nodetach(xp, self.weight[...], device=device))
        if self.use_bias:
            out = out + xp_asarray_nodetach(xp, self.bias[...], device=device)
        return out


class SO3Linear(_AffineMap):
    """
    Focus-aware degree-wise linear self-interaction.

    For each focus and degree l, all orders m share the same channel map.
    The map mixes channels independently at each (l, m) and adds the optional
    bias only at l = 0.

    Notes
    -----
    - Weight storage: ``(lmax+1, C_in, F*C_out)``.
    - Bias storage: ``(F*C_out,)``, only applied to ``l=0`` scalar components.
    - Runtime view restores weights to ``(lmax+1, C_in, F, C_out)`` via reshape.
    - ``expand_index`` maps each packed ``(l,m)`` position to its ``l`` value.
    - Einsum ``ndfi,difo->ndfo`` keeps the whole multi-focus path vectorized.
    - In HybridMuon slice mode, each ``(C_in, F*C_out)`` slice gets independent
      NS update with stable rectangular scaling.

    Parameters
    ----------
    lmax
        Maximum spherical harmonic degree.
    in_channels
        Number of input channels per (l, m) coefficient.
    out_channels
        Number of output channels per (l, m) coefficient.
    n_focus
        Number of focus streams.
    precision
        Parameter precision.
    mlp_bias
        Whether to use bias for l=0 (scalar) components.
    trainable
        Whether parameters are trainable.
    seed
        Random seed for weight initialization.
    init_std
        If given, use normal(0, init_std) for all weights instead of default
        trunc-normal fan-in/fan-out init. Use 0.0 for zero initialization.
    """

    _record_name = "SO3Linear"
    _dimensions = ("lmax", "in_channels", "out_channels", "n_focus")
    _bias_key = "mlp_bias"
    expert_cls: ClassVar[type[ExpertSO3Linear]]

    def __init__(
        self,
        *,
        lmax: int,
        in_channels: int,
        out_channels: int,
        n_focus: int = 1,
        precision: str = DEFAULT_PRECISION,
        mlp_bias: bool = False,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        init_std: float | None = None,
    ) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.n_focus = int(n_focus)
        self.precision = precision
        self.trainable = bool(trainable)
        self.mlp_bias = bool(mlp_bias)
        prec = PRECISION_DICT[self.precision.lower()]

        # === Step 1. Per-l weight matrix with focus folded on output axis ===
        # Storage: (lmax+1, C_in, F*C_out); runtime view: (lmax+1, C_in, F, C_out).
        num_l = self.lmax + 1
        weight = np.empty(
            (num_l, self.in_channels, self.n_focus * self.out_channels),
            dtype=prec,
        )
        if init_std is not None:
            if init_std == 0.0:
                weight[...] = 0.0
            else:
                rng = np.random.default_rng(seed)
                weight[...] = rng.normal(0.0, float(init_std), size=weight.shape)
        else:
            for l_idx in range(num_l):
                init_trunc_normal_fan_in_out(
                    weight[l_idx],
                    child_seed(seed, 1000 + l_idx),
                )

        # === Step 2. Bias only for l=0 (scalar components) ===
        self._init_affine(weight, self.mlp_bias)

        # === Step 3. Precompute expand_index for weight lookup ===
        set_buffer(self, "expand_index", map_degree_idx(self.lmax))

    def call(self, x: Any) -> Any:
        """
        Parameters
        ----------
        x
            Input features with shape (N, D, F, C_in) where D=(lmax+1)^2.

        Returns
        -------
        Array
            Projected features with shape (N, D, F, C_out).
        """
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        weight = xp.reshape(
            xp_asarray_nodetach(xp, self.weight[...], device=device),
            (self.lmax + 1, self.in_channels, self.n_focus, self.out_channels),
        )
        expand_index = xp_asarray_nodetach(xp, self.expand_index, device=device)
        bias = None
        if self.mlp_bias:
            bias = xp.reshape(
                xp_asarray_nodetach(xp, self.bias[...], device=device),
                (self.n_focus, self.out_channels),
            )
        return mix_degree_channels(x, weight, bias, expand_index)

    def call_scalar(self, x: Any) -> Any:
        """Project only the ``l=0`` coefficient.

        Parameters
        ----------
        x : Array
            Input features with shape ``(N, D, F, C_in)``.

        Returns
        -------
        Array
            Scalar output with shape ``(N, 1, F, C_out)``.

        Notes
        -----
        Degree-wise weights never mix distinct ``(l, m)`` coefficients. A
        scalar-only consumer can therefore select the input and weight before
        the contraction instead of computing and discarding all ``l > 0``
        outputs.
        """
        xp = array_api_compat.array_namespace(x)
        weight = xp.reshape(
            xp_asarray_nodetach(
                xp, self.weight[0, ...], device=array_api_compat.device(x)
            ),
            (self.in_channels, self.n_focus, self.out_channels),
        )
        out = xp_einsum("ndfi,ifo->ndfo", x[:, 0:1, :, :], weight)
        if self.mlp_bias:
            bias = xp.reshape(
                xp_asarray_nodetach(
                    xp, self.bias[...], device=array_api_compat.device(x)
                ),
                (self.n_focus, self.out_channels),
            )
            out = out + bias[None, None, ...]
        return out

    def serialize(self) -> dict[str, Any]:
        """Include the packed coefficient-to-degree map in the affine record."""
        data = super().serialize()
        data["@variables"]["expand_index"] = to_numpy_array(self.expand_index)
        return data

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        check_layout(self, variables, "expand_index")
        super()._load_variables(variables)


class ExpertChannelLinear(ExpertWeights, ChannelLinear):
    """Expert variant of :class:`ChannelLinear`.

    See :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`.
    """

    PLAIN = ChannelLinear


class ExpertFocusLinear(ExpertWeights, FocusLinear):
    """Expert variant of :class:`FocusLinear`.

    See :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`.
    """

    PLAIN = FocusLinear

    def _chunk_affine(self, x: Any, weight: Any, bias: Any) -> Any:
        """
        Apply one weight and one bias to every chunk of rows.

        The product is batched over the chunks and the focus streams.

        Parameters
        ----------
        x
            Chunks of rows with shape (n_chunks, m, F, C).
        weight
            Weight of every chunk with shape (n_chunks, C, F * Cout).
        bias
            Bias of every chunk with shape (n_chunks, F * Cout), or None.

        Returns
        -------
        Array
            Chunks of rows with shape (n_chunks, m, F, Cout).
        """
        xp = array_api_compat.array_namespace(x)
        n_chunks = x.shape[0]
        weight = xp.reshape(
            weight, (n_chunks, weight.shape[1], self.n_focus, self.out_channels)
        )
        out = xp_matmul(
            xp.permute_dims(x, (0, 2, 1, 3)), xp.permute_dims(weight, (0, 2, 1, 3))
        )  # (n_chunks, F, m, Cout)
        if bias is not None:
            out = out + xp.reshape(bias, (n_chunks, self.n_focus, 1, self.out_channels))
        return xp.permute_dims(out, (0, 2, 1, 3))


class ExpertSO3Linear(ExpertWeights, SO3Linear):
    """Expert variant of :class:`SO3Linear`.

    Every increment keeps the degree-wise layout of the weight, so the map
    stays equivariant for any conditions (see
    :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`).
    """

    PLAIN = SO3Linear

    def call_scalar(self, x: Any, weights: Any) -> Any:
        """Project only the ``l=0`` coefficient with the weight of every row.

        Parameters
        ----------
        x : Array
            Input features with shape ``(R, D, F, C_in)``.
        weights
            Weight and bias of this map for every chunk of rows.

        Returns
        -------
        Array
            Scalar output with shape ``(R, 1, F, C_out)``.
        """
        return self._affine(x[:, 0:1, :, :], weights)

    def _chunk_affine(self, x: Any, weight: Any, bias: Any) -> Any:
        """
        Apply one weight and one bias to every chunk of rows.

        The coefficients of a degree are contiguous in the packed layout, so
        every degree present in ``x`` is one product with the weight of that
        degree, batched over the chunks and the focus streams. The bias acts
        on the scalar coefficient alone.

        Parameters
        ----------
        x
            Chunks of rows with shape (n_chunks, m, D, F, C), where ``D``
            covers whole degrees from ``l = 0`` on.
        weight
            Weight of every chunk and degree with shape
            (n_chunks, lmax + 1, C, F * Cout).
        bias
            Bias of every chunk with shape (n_chunks, F * Cout), or None.

        Returns
        -------
        Array
            Chunks of rows with shape (n_chunks, m, D, F, Cout).
        """
        xp = array_api_compat.array_namespace(x)
        n_chunks, n_rows, n_coeff = x.shape[0], x.shape[1], x.shape[2]
        weight = xp.reshape(
            weight,
            (n_chunks, self.lmax + 1, weight.shape[2], self.n_focus, self.out_channels),
        )
        outs = []
        for degree in range(self.lmax + 1):
            first, last = degree * degree, (degree + 1) * (degree + 1)
            if first >= n_coeff:
                break
            rows = xp.reshape(
                xp.permute_dims(x[:, :, first:last, :, :], (0, 3, 1, 2, 4)),
                (n_chunks, self.n_focus, n_rows * (last - first), x.shape[-1]),
            )
            out = xp_matmul(
                rows, xp.permute_dims(weight[:, degree, ...], (0, 2, 1, 3))
            )  # (n_chunks, F, m * (2l+1), Cout)
            if degree == 0 and bias is not None:
                out = out + xp.reshape(
                    bias, (n_chunks, self.n_focus, 1, self.out_channels)
                )
            outs.append(
                xp.permute_dims(
                    xp.reshape(
                        out,
                        (
                            n_chunks,
                            self.n_focus,
                            n_rows,
                            last - first,
                            self.out_channels,
                        ),
                    ),
                    (0, 2, 3, 1, 4),
                )
            )
        return outs[0] if len(outs) == 1 else xp.concat(outs, axis=2)


ChannelLinear.expert_cls = ExpertChannelLinear
FocusLinear.expert_cls = ExpertFocusLinear
SO3Linear.expert_cls = ExpertSO3Linear
