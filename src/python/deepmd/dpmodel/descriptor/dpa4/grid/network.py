# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Grid-space nonlinearities for DPA4/SeZM coefficient tensors.

A grid net uses F focus streams and K frames. In the canonical layout,
self mode splits an (N, D, F, 2*K*C) tensor into equal operands. Cross mode
takes separate query and context tensors and expands their frame axes when
needed. The nfdc and fndc layouts place the focus axis second and first,
respectively. Cross mode also accepts flat tensors with shape (N, D, F*C).
The grid field has shape (N, G, F, C).

The only nonlinear scalar functions are SwiGLU, sigmoid, and softmax on the
``l=0`` scalar branch.  Non-scalar grid values use channel-linear maps and
point-wise products so equivariance is governed by the projector quadrature.
"""

from __future__ import (
    annotations,
)

import math
from abc import (
    abstractmethod,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
)

import array_api_compat
import numpy as np
import torch

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    coefficient_layout as coefficient_indices,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.so3 import (
    ChannelLinear,
    FocusLinear,
)
from deepmd.dpmodel.descriptor.dpa4.grid.projection import (
    BaseGridProjector,
    S2GridProjector,
    SO3GridProjector,
    resolve_s2_grid_resolution,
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
    SwiGLU,
    split_pair,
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
    collect_module_variables,
    read_layer_record,
    restore_module_variables,
    restore_weights,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
    xp_einsum,
    xp_matmul,
    xp_sigmoid,
    xp_softmax,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

GridNetLayout = Literal["ndfc", "nfdc", "fndc", "flat"]
GridNetMode = Literal["self", "cross"]
GridNetOp = Literal["glu", "mlp", "branch"]


def grid_operation(mlp: bool, branches: int) -> tuple[GridNetOp, int]:
    """Resolve scalar-routed products before polynomial and plain products."""
    if branches > 0:
        return "branch", branches
    return ("mlp" if mlp else "glu"), 1


def _build_frame_degree_index(
    *,
    lmax: int,
    mmax: int,
    coefficient_layout: str,
) -> np.ndarray:
    """Build the per-coefficient degree index used by frame channel mixers."""
    layout = str(coefficient_layout).lower()
    if layout not in {"m_major", "packed"}:
        raise ValueError("`coefficient_layout` must be either 'packed' or 'm_major'")
    return coefficient_indices(lmax, mmax, m_major=layout == "m_major")[1]


def _build_so3_scalar_product_weight(
    projector: SO3GridProjector,
) -> np.ndarray:
    """Build the Haar inner-product weight for every ``(l, m, k)`` slot.

    Real Wigner-D coefficients obey
    ``integral D_lmk D_l'm'k' dR = delta_ll' delta_mm' delta_kk' / (2*l+1)``.
    Frame slots with ``abs(k) > l`` are structural zeros in the regular SeZM
    layout and therefore receive zero weight.
    """
    degree_index = _build_frame_degree_index(
        lmax=projector.lmax,
        mmax=projector.mmax,
        coefficient_layout=projector.coefficient_layout,
    ).reshape(-1, 1)
    frame_values = np.asarray(projector.frame_set, dtype=np.int64).reshape(1, -1)
    valid_frame = np.abs(frame_values) <= degree_index
    dtype = PRECISION_DICT[projector.precision.lower()]
    degree_weight = (1.0 / (2 * degree_index + 1)).astype(dtype)
    return valid_frame.astype(dtype) * degree_weight


def _project_frames(
    coeff: Any,
    proj: ChannelLinear,
    n_frames: int,
    *expert_args: Any,
) -> Any:
    """
    Apply a channel-only linear map to each Wigner-D frame independently.

    Parameters
    ----------
    coeff : Array
        Frame-packed coefficients with shape ``(N, D, F, n_frames * C_in)``.
    proj : ChannelLinear
        Linear map acting on the per-frame channel axis (``C_in -> C_out``).
    n_frames : int
        Number of Wigner-D frames packed along the trailing axis.
    *expert_args
        The route of an expert map (see
        :func:`~deepmd.dpmodel.nn.experts.linear.map_args`); none for a
        plain map.

    Returns
    -------
    Array
        Projected coefficients with shape ``(N, D, F, n_frames * C_out)``.

    Notes
    -----
    The projectors act on coefficient and frame axes and commute with
    bias-free channel maps. The same maps can therefore act on D * K
    coefficient slots or G grid points.
    """
    xp = array_api_compat.array_namespace(coeff)
    n_batch, coeff_dim, n_focus, n_channels = coeff.shape
    projected = proj(
        xp.reshape(
            coeff, (n_batch, coeff_dim, n_focus, n_frames, n_channels // n_frames)
        ),
        *expert_args,
    )
    return xp.reshape(
        projected, (n_batch, coeff_dim, n_focus, n_frames * projected.shape[-1])
    )


class GridProduct(ExpertContainer, Module):
    """Parameter-free quadratic grid product ``u(g) * v(g)``."""

    # The product has no parameters, hence no expert maps.
    experts = None

    def call(
        self,
        left: Any,
        right: Any,
        scalar_pair: Any,
        *,
        product: Callable[..., Any],
        direct_scalar: bool = False,
        route: Any = None,
    ) -> Any:
        """Apply the selected quadratic product without channel maps."""
        return product(left, right)


class GridMLP(ExpertContainer, Module):
    """Polynomial point-wise MLP applied independently at every grid point."""

    def __init__(
        self,
        *,
        channels: int,
        mode: GridNetMode,
        n_frames: int,
        precision: str = DEFAULT_PRECISION,
        experts: Sequence[int] | None = None,
        trainable: bool,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.mode = str(mode).lower()
        if self.mode not in {"self", "cross"}:
            raise ValueError("`mode` must be either 'self' or 'cross'")
        self.n_frames = int(n_frames)
        self.precision = precision
        self.experts = None if experts is None else expert_counts(experts)
        self.trainable = bool(trainable)
        self.input_channels = (
            2 * self.channels if self.mode == "self" else self.channels
        )
        self.hidden_channels = 2 * self.channels
        self.left_proj = linear_with_experts(
            ChannelLinear,
            self.experts,
            in_channels=self.input_channels,
            out_channels=self.hidden_channels,
            precision=precision,
            bias=False,
            trainable=trainable,
            seed=child_seed(seed, 0),
        )
        self.right_proj = linear_with_experts(
            ChannelLinear,
            self.experts,
            in_channels=self.input_channels,
            out_channels=self.hidden_channels,
            precision=precision,
            bias=False,
            trainable=trainable,
            seed=child_seed(seed, 1),
        )
        self.out_proj = linear_with_experts(
            ChannelLinear,
            self.experts,
            in_channels=self.hidden_channels,
            out_channels=self.channels,
            precision=precision,
            bias=False,
            trainable=trainable,
            seed=child_seed(seed, 2),
        )

    def call(
        self,
        left: Any,
        right: Any,
        scalar_pair: Any,
        *,
        product: Callable[..., Any],
        direct_scalar: bool = False,
        route: Any = None,
    ) -> Any:
        """Project the operands, apply the quadratic product and mix its channels.

        Self mode uses both operands in each projection. Cross mode keeps
        the query and context separate. A direct scalar product returns
        only the frame-zero channels.
        """
        left, right = self._project_operands(left, right, route)
        coeff = product(left, right)
        out_args = map_args(route, 2)
        if direct_scalar:
            return self.out_proj(coeff, *out_args)
        return _project_frames(coeff, self.out_proj, self.n_frames, *out_args)

    def _project_operands(
        self,
        left: Any,
        right: Any,
        route: Any = None,
    ) -> tuple[Any, Any]:
        """Apply the two coefficient-space channel projections."""
        xp = array_api_compat.array_namespace(left)
        if self.mode == "self":
            n_channels = left.shape[-1]
            shape = (*left.shape[:-1], self.n_frames, n_channels // self.n_frames)
            fused = xp.reshape(
                xp.concat([xp.reshape(left, shape), xp.reshape(right, shape)], axis=-1),
                (*left.shape[:-1], 2 * n_channels),
            )  # per-frame concat -> (N, D, F, K*2C)
            left = right = fused
        left = _project_frames(left, self.left_proj, self.n_frames, *map_args(route, 0))
        right = _project_frames(
            right, self.right_proj, self.n_frames, *map_args(route, 1)
        )
        return left, right

    _VARIABLE_MODULES = ("left_proj", "right_proj", "out_proj")

    def _expert_members(self) -> list[str]:
        return list(self._VARIABLE_MODULES)

    def serialize(self) -> dict[str, Any]:
        """Serialize the GridMLP to a dict."""
        return {
            "@class": "GridMLP",
            "@version": 1,
            "config": {
                "channels": self.channels,
                "mode": self.mode,
                "n_frames": self.n_frames,
                "precision": precision_name(self.precision),
                "experts": self.experts,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": collect_module_variables(self, self._VARIABLE_MODULES),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> GridMLP:
        """Deserialize a GridMLP from a dict."""
        config, variables = read_layer_record(data, "GridMLP")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, Any]) -> None:
        restore_module_variables(self, variables, self._VARIABLE_MODULES)


class GridBranch(ExpertContainer, Module):
    """
    Scalar-routed polynomial mixer over grid product branches.

    The softmax sees only invariant scalar inputs.  Each branch is a
    quadratic product of grid fields, so rotations only act through the grid
    argument and the operation remains as band-limited as the product path.
    """

    def __init__(
        self,
        *,
        channels: int,
        n_branches: int,
        n_frames: int,
        precision: str = DEFAULT_PRECISION,
        experts: Sequence[int] | None = None,
        trainable: bool,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.n_branches = int(n_branches)
        if self.n_branches < 1:
            raise ValueError("`n_branches` must be positive")
        self.n_frames = int(n_frames)
        self.precision = precision
        self.experts = None if experts is None else expert_counts(experts)
        self.trainable = bool(trainable)
        self.left_proj = linear_with_experts(
            ChannelLinear,
            self.experts,
            in_channels=self.channels,
            out_channels=self.n_branches * self.channels,
            precision=precision,
            bias=False,
            trainable=trainable,
            seed=child_seed(seed, 0),
        )
        self.right_proj = linear_with_experts(
            ChannelLinear,
            self.experts,
            in_channels=self.channels,
            out_channels=self.n_branches * self.channels,
            precision=precision,
            bias=False,
            trainable=trainable,
            seed=child_seed(seed, 1),
        )
        # A single branch has unit probability. Keep the unused router
        # frozen in checkpoints and omit it from expert maps.
        self.router = linear_with_experts(
            ChannelLinear,
            self.experts if self.n_branches > 1 else None,
            in_channels=2 * self.channels,
            out_channels=self.n_branches,
            precision=precision,
            bias=False,
            trainable=trainable and self.n_branches > 1,
            seed=child_seed(seed, 2),
        )
        self.out_proj = linear_with_experts(
            ChannelLinear,
            self.experts,
            in_channels=self.channels,
            out_channels=self.channels,
            precision=precision,
            bias=False,
            trainable=trainable,
            seed=child_seed(seed, 3),
        )

    def call(
        self,
        left: Any,
        right: Any,
        scalar_pair: Any,
        *,
        product: Callable[..., Any],
        direct_scalar: bool = False,
        route: Any = None,
    ) -> Any:
        """Project the two operands before mixing their routed products."""
        left, right = self.project_operands(left, right, route)
        return self.mix(
            left,
            right,
            scalar_pair,
            product=product,
            direct_scalar=direct_scalar,
            route=route,
        )

    def project_operands(
        self,
        left: Any,
        right: Any,
        route: Any = None,
    ) -> tuple[Any, Any]:
        """
        Apply the branch input projections to the two coefficient operands.

        Both maps act only on the channel axis and have no bias. A frozen
        network can compose each map with the preceding degree-wise input
        projection in evaluation order (see
        :meth:`~deepmd.dpmodel.descriptor.dpa4.network.ffn.EquivariantFFN.prepare_inference_weights`).

        Parameters
        ----------
        left, right : Array
            Coefficient operands with shape ``(N, D, F, n_frames * C)``.
        route : UnitRoute, optional
            Route of the rows; required with ``experts``.

        Returns
        -------
        tuple of Array
            Projected operands, each with shape
            ``(N, D, F, n_frames * n_branches * C)``.
        """
        left = _project_frames(left, self.left_proj, self.n_frames, *map_args(route, 0))
        right = _project_frames(
            right, self.right_proj, self.n_frames, *map_args(route, 1)
        )
        return left, right

    def mix(
        self,
        left: Any,
        right: Any,
        scalar_pair: Any,
        *,
        product: Callable[..., Any],
        direct_scalar: bool = False,
        route: Any = None,
    ) -> Any:
        """Mix projected products with weights from the original scalar pair.

        The product contracts the branch axis on the grid, on parity
        coefficients or on the scalar readout, according to the projector.
        """
        weights = None
        if self.n_branches > 1:
            weights = xp_softmax(self.router(scalar_pair, *map_args(route, 2)))
        coeff = product(left, right, weights)
        out_args = map_args(route, -1)
        if direct_scalar:
            return self.out_proj(coeff, *out_args)
        return _project_frames(coeff, self.out_proj, self.n_frames, *out_args)

    _VARIABLE_MODULES = ("left_proj", "right_proj", "router", "out_proj")

    def _expert_members(self) -> list[str]:
        # The router of a single branch is frozen and stays a plain map.
        return [
            name
            for name in self._VARIABLE_MODULES
            if name != "router" or self.n_branches > 1
        ]

    def serialize(self) -> dict[str, Any]:
        """Serialize the GridBranch to a dict."""
        return {
            "@class": "GridBranch",
            "@version": 1,
            "config": {
                "channels": self.channels,
                "n_branches": self.n_branches,
                "n_frames": self.n_frames,
                "precision": precision_name(self.precision),
                "experts": self.experts,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": collect_module_variables(self, self._VARIABLE_MODULES),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> GridBranch:
        """Deserialize a GridBranch from a dict."""
        config, variables = read_layer_record(data, "GridBranch")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, Any]) -> None:
        restore_module_variables(self, variables, self._VARIABLE_MODULES)


class _FrameMap(Module):
    """Degree-wise projection between channel and frame layouts."""

    def __init__(
        self,
        *,
        lmax: int,
        mmax: int,
        coefficient_layout: str,
        n_frames: int,
        channels: int,
        precision: str = DEFAULT_PRECISION,
        trainable: bool,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.mmax = int(mmax)
        self.coefficient_layout = str(coefficient_layout).lower()
        self.n_frames = int(n_frames)
        self.channels = int(channels)
        self.precision = precision
        self.trainable = bool(trainable)
        set_buffer(
            self,
            "degree_index",
            _build_frame_degree_index(
                lmax=self.lmax,
                mmax=self.mmax,
                coefficient_layout=self.coefficient_layout,
            ),
        )
        prec = PRECISION_DICT[self.precision.lower()]
        rng = np.random.default_rng(seed)
        width_in, width_out = self._channel_shape()
        bound = 1.0 / math.sqrt(width_in)
        shape = (self.lmax + 1, width_in, width_out)
        weight = rng.uniform(-bound, bound, size=shape).astype(prec)
        set_parameter(self, "weight", weight, trainable=self.trainable)

    @abstractmethod
    def _channel_shape(self) -> tuple[int, int]:
        """Return input and output widths with frames folded into channels."""

    def call(self, coeff: Any) -> Any:
        """Map ``(N, D, F, C_in)`` coefficients to ``(N, D, F, C_out)``."""
        xp = array_api_compat.array_namespace(coeff)
        device = array_api_compat.device(coeff)
        weight = xp_asarray_nodetach(xp, self.weight[...], device=device)
        degree_index = xp_asarray_nodetach(xp, self.degree_index, device=device)
        weight = xp.take(weight, degree_index, axis=0)
        return xp_einsum("ndfi,dio->ndfo", coeff, weight)

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        restore_weights(self, variables, "weight")

    def serialize(self) -> dict[str, Any]:
        """Serialize a degree-wise frame projection."""
        return {
            "@class": type(self).__name__,
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "mmax": self.mmax,
                "coefficient_layout": self.coefficient_layout,
                "n_frames": self.n_frames,
                "channels": self.channels,
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": {"weight": to_numpy_array(self.weight)},
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> _FrameMap:
        """Restore a degree-wise frame projection."""
        if data["@class"] != cls.__name__:
            raise ValueError(f"Invalid class for {cls.__name__}: {data['@class']}")
        check_version_compatibility(int(data["@version"]), 1, 1)
        obj = cls(**data["config"])
        obj._load_variables(data["@variables"])
        return obj


class FrameContract(_FrameMap):
    """Contract ``(N, D, F, K*C)`` frame coefficients to ``(N, D, F, C)``."""

    def _channel_shape(self) -> tuple[int, int]:
        return self.n_frames * self.channels, self.channels

    def call_scalar(self, coeff: Any) -> Any:
        """Contract the single ``l=0`` coefficient with its frame weights.

        Parameters
        ----------
        coeff : Array
            Scalar coefficient with shape ``(N, 1, F, K*C)``.

        Returns
        -------
        Array
            Contracted scalar with shape ``(N, 1, F, C)``.
        """
        xp = array_api_compat.array_namespace(coeff)
        weight = xp_asarray_nodetach(
            xp, self.weight[0:1, ...], device=array_api_compat.device(coeff)
        )
        return xp_einsum("ndfi,dio->ndfo", coeff, weight)


class FrameExpand(_FrameMap):
    """Expand ``(N, D, F, C)`` coefficients to ``(N, D, F, K*C)``."""

    def _channel_shape(self) -> tuple[int, int]:
        return self.channels, self.n_frames * self.channels


class BaseGridNet(ExpertContainer, Module):
    """
    Shared implementation for S2 and SO(3) grid nets.

    Self mode splits one tensor into two feature groups. Cross mode
    multiplies features derived separately from the query and context.

    With ``experts`` the scalar gate and the maps of the grid operation are
    expert maps (see
    :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`), which the
    route passed to :meth:`call` selects for every row.
    """

    _record_name: ClassVar[str]
    _quadrature_fields: ClassVar[tuple[str, ...]]

    def __init__(
        self,
        *,
        projector: BaseGridProjector,
        parity: bool = False,
        channels: int,
        n_focus: int,
        mode: GridNetMode,
        op_type: GridNetOp,
        precision: str = DEFAULT_PRECISION,
        layout: GridNetLayout,
        mlp_bias: bool,
        trainable: bool,
        grid_branches: int = 1,
        frame_expand: Module | None = None,
        frame_contract: Module | None = None,
        residual_scale_init: float | None = None,
        experts: Sequence[int] | None = None,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.experts = None if experts is None else expert_counts(experts)
        if self.experts is not None and (
            frame_expand is not None or residual_scale_init is not None
        ):
            raise ValueError(
                "the expert maps cover the scalar gate and the grid operation; a "
                "grid net with frame maps or a residual scale takes none"
            )
        self.projector = projector
        self.parity = bool(parity)
        self.lmax = int(projector.lmax)
        self.precision = precision
        self.channels = int(channels)
        self.n_focus = int(n_focus)
        self.n_frames = int(projector.n_frames)
        self.grid_branches = int(grid_branches)
        self.mode = str(mode).lower()
        if self.mode not in {"self", "cross"}:
            raise ValueError("`mode` must be either 'self' or 'cross'")
        self.op_type = str(op_type).lower()
        if self.op_type not in {"glu", "mlp", "branch"}:
            raise ValueError("`op_type` must be one of 'glu', 'mlp', or 'branch'")
        self.layout = str(layout).lower()
        if self.layout not in {"ndfc", "nfdc", "fndc", "flat"}:
            raise ValueError(
                "`layout` must be one of 'ndfc', 'nfdc', 'fndc', or 'flat'"
            )
        if self.mode == "self" and self.layout == "flat":
            raise ValueError("`layout='flat'` is only supported for cross grid nets")
        self.mlp_bias = bool(mlp_bias)
        self.trainable = bool(trainable)
        self.expanded_channels = self.n_frames * self.channels
        self.frame_expand = frame_expand
        self.frame_contract = frame_contract
        self.query_channels = (
            2 * self.expanded_channels
            if self.mode == "self"
            else (
                self.channels
                if self.frame_expand is not None
                else self.expanded_channels
            )
        )
        self.context_channels = (
            self.channels if self.frame_expand is not None else self.expanded_channels
        )
        self.output_channels = (
            self.channels if self.frame_contract is not None else self.expanded_channels
        )
        self.frame_zero_index = int(getattr(projector, "frame_zero_index", 0))
        scalar_product_weight = (
            _build_so3_scalar_product_weight(projector)
            if isinstance(projector, SO3GridProjector)
            else None
        )
        set_buffer(
            self,
            "_scalar_product_weight",
            scalar_product_weight,
            persistent=False,
        )

        self._set_grid_projection()
        self.scalar_act = SwiGLU()
        self.scalar_gate = linear_with_experts(
            FocusLinear,
            self.experts,
            in_channels=2 * self.channels,
            out_channels=self.channels,
            n_focus=self.n_focus,
            precision=self.precision,
            bias=self.mlp_bias,
            trainable=trainable,
            seed=child_seed(seed, 0),
            init_std=0.01,
        )
        if self.op_type == "mlp":
            self.grid_op: Module = GridMLP(
                channels=self.channels,
                mode=self.mode,
                n_frames=self.n_frames,
                precision=self.precision,
                experts=self.experts,
                trainable=trainable,
                seed=child_seed(seed, 1),
            )
        elif self.op_type == "branch":
            self.grid_op = GridBranch(
                channels=self.channels,
                n_branches=grid_branches,
                n_frames=self.n_frames,
                precision=self.precision,
                experts=self.experts,
                trainable=trainable,
                seed=child_seed(seed, 1),
            )
        else:
            self.grid_op = GridProduct()

        self.residual_scale_init = residual_scale_init

        if residual_scale_init is None:
            self.residual_scale: np.ndarray | None = None
        else:
            prec = PRECISION_DICT[self.precision.lower()]
            set_parameter(
                self,
                "residual_scale",
                np.full(
                    (self.n_focus, self.output_channels),
                    float(residual_scale_init),
                    dtype=prec,
                ),
                trainable=self.trainable,
            )

        self.register_load_state_dict_post_hook(_refresh_grid_projection)
        self._combine_grid_projection = self.projector.coeff_dim // self.n_frames <= 25

    def _grid_parity(self) -> np.ndarray:
        """Return degree parity in the projector's coefficient and frame order."""
        projector = self.projector
        degrees = _build_frame_degree_index(
            lmax=projector.lmax,
            mmax=projector.mmax,
            coefficient_layout=projector.coefficient_layout,
        )
        return np.repeat(degrees % 2, projector.n_frames)

    @torch.inference_mode(False)
    def _set_grid_projection(
        self,
        matrices: tuple[np.ndarray, np.ndarray] | None = None,
        *,
        antipodal_half: bool = False,
    ) -> None:
        """Build the quadratic projection plan from the projector buffers."""
        projector = self.projector
        # Closed grids intertwine inversion by a point permutation. Other
        # grids separate even and odd degree reads in the quadratic product;
        # scalar routers and channel maps commute with this projection.
        project_inversion = self.parity and (
            (isinstance(projector, SO3GridProjector) and projector.kmax > 0)
            or (
                isinstance(projector, S2GridProjector)
                and projector.grid_method == "e3nn"
                and (
                    projector.phi_resolution % 2 != 0
                    or projector.theta_resolution % 2 != 0
                )
            )
        )
        self._project_inversion = antipodal_half or project_inversion
        order = restore = None
        self._grid_even_count = 0
        if self._project_inversion:
            parity = self._grid_parity()
            self._grid_even_count = int(np.count_nonzero(parity == 0))
            order = np.argsort(parity, kind="stable")
            restore = np.argsort(order)
        set_buffer(self, "_grid_order", order, persistent=False)
        set_buffer(self, "_grid_restore", restore, persistent=False)
        synthesis, analysis = (None, None) if matrices is None else matrices
        set_buffer(self, "_custom_synthesis", synthesis, persistent=False)
        set_buffer(self, "_custom_analysis", analysis, persistent=False)
        self._grid_size = int(self._to_grid_mat.shape[0])

    @property
    def _to_grid_mat(self) -> Any:
        if self._custom_synthesis is not None:
            return self._custom_synthesis
        return self.projector.to_grid_mat

    @property
    def _from_grid_mat(self) -> Any:
        if self._custom_analysis is not None:
            return self._custom_analysis
        return self.projector.from_grid_mat

    def _expert_members(self) -> list[str]:
        return ["scalar_gate", "grid_op"]

    def call(
        self,
        query: Any,
        context: Any = None,
        route: Any = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Any:
        """
        Apply the configured grid net and restore the input layout.

        Parameters
        ----------
        query : Array
            Query coefficient tensor in the configured layout.
        context : Array, optional
            Context coefficient tensor for cross mode.
        route : UnitRoute, optional
            Route of the rows of ``query`` with the weights of
            :meth:`expert_maps`; required with ``experts``.

        Returns
        -------
        Array
            Grid-net output in the configured layout.
        """
        return self._forward(
            query, context, route, scalar_only=False, functions=functions
        )

    def call_scalar(
        self,
        query: Any,
        context: Any = None,
        route: Any = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Any:
        """Apply the grid net and return only the scalar coefficient.

        Parameters
        ----------
        query : Array
            Query coefficient tensor in the configured layout.
        context : Array, optional
            Optional context coefficient tensor for cross mode.
        route : UnitRoute, optional
            Route of the rows of ``query`` with the weights of
            :meth:`expert_maps`; required with ``experts``.

        Returns
        -------
        Array
            Grid-net output with the degree axis restricted to ``l=0``.

        Notes
        -----
        The final SeZM readout consumes only ``l=0``. SO(3) Haar orthogonality
        reduces its quadratic grid projection to a weighted coefficient inner
        product. Other projectors restrict the inverse grid projection to the
        scalar row. An underintegrated quadrature can differ from the Haar
        inner product and may require the scalar row of the full projection.
        """
        return self._forward(
            query, context, route, scalar_only=True, functions=functions
        )

    def call_projected(
        self,
        left: Any,
        right: Any,
        scalar_pair: Any,
        *,
        scalar_only: bool = False,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Any:
        """Apply a self-mode branch grid net to already projected operands.

        A frozen :class:`~deepmd.dpmodel.descriptor.dpa4.network.ffn.EquivariantFFN`
        composes the branch input projections into its first SO(3) linear map.
        The scalar pair stays the unprojected ``l = 0`` frame-zero slice of the
        two operands, which feeds the SwiGLU scalar path, the scalar gate and
        the branch router exactly as in :meth:`call`.

        Parameters
        ----------
        left, right : Array
            Projected operands with shape ``(N, D, F, n_frames * n_branches * C)``
            in the ``ndfc`` layout.
        scalar_pair : Array
            Unprojected scalar pair with shape ``(N, F, 2*C)``.
        scalar_only : bool
            Return only the ``l = 0`` coefficient, as :meth:`call_scalar`.

        Returns
        -------
        Array
            Output with shape ``(N, D, F, n_frames * C)``, or ``(N, 1, F,
            n_frames * C)`` when ``scalar_only``.
        """
        if self.mode != "self" or self.layout != "ndfc" or self.op_type != "branch":
            raise ValueError(
                "projected operands require a self-mode branch grid net in the "
                f"ndfc layout, got mode={self.mode!r}, layout={self.layout!r}, "
                f"op_type={self.op_type!r}"
            )
        xp = array_api_compat.array_namespace(left)
        scalar_pair = xp.astype(
            scalar_pair, get_xp_precision(xp, self.precision), copy=False
        )
        out = self._apply_pair(
            left,
            right,
            scalar_pair,
            None,
            scalar_only=scalar_only,
            projected=True,
            functions=functions,
        )
        return xp.astype(out, left.dtype, copy=False)

    def _forward(
        self,
        query: Any,
        context: Any,
        route: Any,
        *,
        scalar_only: bool,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Any:
        """Run the shared full or scalar-only grid path."""
        # === Step 1. Normalize the input layout and build product operands ===
        xp = array_api_compat.array_namespace(query)
        input_dtype = query.dtype
        query_ndfc = self._to_ndfc(query)
        left, right, scalar_pair = self._prepare_pair(query_ndfc, context)

        # === Step 2. Apply the grid operation and the scalar path ===
        coeff_out = self._apply_pair(
            left,
            right,
            scalar_pair,
            route,
            scalar_only=scalar_only,
            projected=False,
            functions=functions,
        )

        # === Step 3. Restore the caller layout and dtype ===
        return self._restore_layout(xp.astype(coeff_out, input_dtype, copy=False))

    def _apply_pair(
        self,
        left: Any,
        right: Any,
        scalar_pair: Any,
        route: Any,
        *,
        scalar_only: bool,
        projected: bool,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Any:
        """Apply the grid operation and scalar path to ``ndfc`` operands.

        ``projected`` operands already carry the input projections of a branch
        grid operation, which then only mixes them.
        """
        xp = array_api_compat.array_namespace(left)
        # The scalar row of a full quadrature and the analytic Haar
        # contraction differ on underintegrated grids.
        grid = functions.layers.get(self)
        restrict = scalar_only and (
            grid is None or self.training or not grid.full_readout
        )
        direct_scalar = restrict and self._scalar_product_weight is not None
        if direct_scalar:
            product = self._scalar_so3_product
        elif restrict and not self._project_inversion:
            product = self._scalar_grid_product
        else:
            product = self._pair_grid if grid is None else grid.product

        grid_op = self.grid_op.mix if projected else self.grid_op
        precision = get_xp_precision(xp, self.precision)
        coeff = grid_op(
            xp.astype(left, precision, copy=False),
            xp.astype(right, precision, copy=False),
            scalar_pair,
            product=product,
            direct_scalar=direct_scalar,
            route=None if route is None else route.maps(1),
        )
        if restrict and self._project_inversion and not direct_scalar:
            coeff = coeff[:, :1, ...]
        coeff = self._apply_scalar_path(
            coeff, scalar_pair, route, compact_scalar=direct_scalar
        )
        coeff = self._contract_frames(coeff, scalar_only=restrict)
        coeff = self._apply_residual_scale(coeff)
        return coeff[:, :1, ...] if scalar_only and not restrict else coeff

    def _prepare_pair(
        self,
        query: Any,
        context: Any,
    ) -> tuple[Any, Any, Any]:
        if self.mode == "self":
            return self._prepare_self_pair(query)
        return self._prepare_cross_pair(query, context)

    def _prepare_self_pair(
        self,
        query: Any,
    ) -> tuple[Any, Any, Any]:
        left, right = self._split_self_query(query)
        if self.n_frames == 1:
            xp = array_api_compat.array_namespace(query)
            scalar_pair = xp.astype(
                query[:, 0, ...], get_xp_precision(xp, self.precision), copy=False
            )
        else:
            scalar_pair = self._make_scalar_pair(left, right)
        return left, right, scalar_pair

    def _prepare_cross_pair(
        self,
        query: Any,
        context: Any,
    ) -> tuple[Any, Any, Any]:
        if context is None:
            raise ValueError("`context` is required when `mode='cross'`")
        context_ndfc = self._to_ndfc(context)
        self._check_last_dim(query, self.context_channels, "query")
        self._check_last_dim(context_ndfc, self.context_channels, "context")
        if self.frame_expand is None:
            scalar_pair = self._make_scalar_pair(query, context_ndfc)
            return query, context_ndfc, scalar_pair

        xp = array_api_compat.array_namespace(query)
        dtype = get_xp_precision(xp, self.precision)
        query = xp.astype(query, dtype, copy=False)
        context_ndfc = xp.astype(context_ndfc, dtype, copy=False)
        scalar_pair = xp.concat((query[:, 0, ...], context_ndfc[:, 0, ...]), axis=-1)
        return (
            self.frame_expand(query),
            self.frame_expand(context_ndfc),
            scalar_pair,
        )

    def _contract_frames(
        self,
        coeff: Any,
        *,
        scalar_only: bool,
    ) -> Any:
        if self.frame_contract is None:
            return coeff
        if scalar_only:
            return self.frame_contract.call_scalar(coeff)
        return self.frame_contract(coeff)

    def _apply_residual_scale(self, coeff: Any) -> Any:
        if self.residual_scale is None:
            return coeff
        xp = array_api_compat.array_namespace(coeff)
        residual_scale = xp_asarray_nodetach(
            xp, self.residual_scale[...], device=array_api_compat.device(coeff)
        )
        residual_scale = xp.astype(residual_scale, coeff.dtype, copy=False)
        return coeff * xp.reshape(
            residual_scale,
            (1, 1, self.n_focus, self.output_channels),
        )

    def _apply_scalar_path(
        self,
        coeff: Any,
        scalar_pair: Any,
        route: Any = None,
        *,
        compact_scalar: bool,
    ) -> Any:
        xp = array_api_compat.array_namespace(coeff)
        scalar_out = self.scalar_act(scalar_pair)
        scalar_gate = xp_sigmoid(self.scalar_gate(scalar_pair, *map_args(route, 0)))
        if compact_scalar:
            scalar_coeff = coeff * scalar_gate[:, None, :, :]
            scalar_coeff = scalar_coeff + scalar_out[:, None, :, :]
            return self._pack_scalar_frame(scalar_coeff)
        n_batch, coeff_dim, n_focus, _ = coeff.shape
        coeff_view = xp.reshape(
            coeff,
            (
                n_batch,
                coeff_dim,
                n_focus,
                self.n_frames,
                self.channels,
            ),
        )
        coeff_view = coeff_view * scalar_gate[:, None, :, None, :]
        # Add the scalar output only to the l=0, k=0 coefficient.
        fzi = self.frame_zero_index
        head = coeff_view[:, :1, :, :, :]
        head = xp.concat(
            [
                head[:, :, :, :fzi, :],
                head[:, :, :, fzi : fzi + 1, :] + scalar_out[:, None, :, None, :],
                head[:, :, :, fzi + 1 :, :],
            ],
            axis=3,
        )
        coeff_view = xp.concat([head, coeff_view[:, 1:, :, :, :]], axis=1)
        return xp.reshape(
            coeff_view, (n_batch, coeff_dim, n_focus, self.expanded_channels)
        )

    def _pack_scalar_frame(self, scalar: Any) -> Any:
        """Embed ``(N, 1, F, C)`` scalars in the ``k=0`` slot of ``K*C``."""
        xp = array_api_compat.array_namespace(scalar)
        device = array_api_compat.device(scalar)
        n_batch, _, n_focus, channels = scalar.shape
        before = xp.zeros(
            (
                n_batch,
                1,
                n_focus,
                self.frame_zero_index,
                channels,
            ),
            dtype=scalar.dtype,
            device=device,
        )
        after = xp.zeros(
            (
                n_batch,
                1,
                n_focus,
                self.n_frames - self.frame_zero_index - 1,
                channels,
            ),
            dtype=scalar.dtype,
            device=device,
        )
        coeff = xp.concat(
            [before, scalar[:, :, :, None, :], after],
            axis=3,
        )
        return xp.reshape(coeff, (n_batch, 1, n_focus, self.expanded_channels))

    def _split_self_query(self, query: Any) -> tuple[Any, Any]:
        self._check_last_dim(query, self.query_channels, "query")
        return split_pair(query)

    def _make_scalar_pair(self, left: Any, right: Any) -> Any:
        xp = array_api_compat.array_namespace(left)
        return xp.astype(
            xp.concat(
                [
                    self._extract_scalar(left),
                    self._extract_scalar(right),
                ],
                axis=-1,
            ),
            get_xp_precision(xp, self.precision),
            copy=False,
        )

    def _extract_scalar(self, coeff: Any) -> Any:
        xp = array_api_compat.array_namespace(coeff)
        n_batch, _, n_focus, _ = coeff.shape
        coeff_view = xp.reshape(
            coeff,
            (
                n_batch,
                coeff.shape[1],
                n_focus,
                self.n_frames,
                self.channels,
            ),
        )
        return coeff_view[:, 0, :, self.frame_zero_index, :]

    def _mix_branches(self, value: Any, weights: Any) -> Any:
        """Reduce branches at each grid point or scalar coefficient."""
        if weights is None:
            return value
        xp = array_api_compat.array_namespace(value)
        branches = xp.reshape(
            value, (*value.shape[:-1], self.grid_branches, self.channels)
        )
        return xp.sum(branches * weights[:, None, :, :, None], axis=3)

    def _pair_grid(self, left: Any, right: Any, weights: Any = None) -> Any:
        """Evaluate a full quadratic product in the projector's parity convention."""
        if self._project_inversion:
            coeff = self._parity_pair_grid(left, right)
            return self._mix_parity_branches(coeff, weights)
        return self._grid_product(left, right, weights, scalar_only=False)

    def _mix_parity_branches(self, coeff: Any, weights: Any) -> Any:
        """Combine the parity-projected coefficients independently in each frame."""
        if weights is None:
            return coeff
        xp = array_api_compat.array_namespace(coeff)
        shape = (*coeff.shape[:3], self.n_frames, self.grid_branches, self.channels)
        value = xp.reshape(coeff, shape)
        return xp.reshape(
            xp_einsum("ndfkhc,nfh->ndfkc", value, weights),
            (*coeff.shape[:3], self.expanded_channels),
        )

    def _scalar_grid_product(self, left: Any, right: Any, weights: Any = None) -> Any:
        """Analyze only the scalar row of a quadratic grid product."""
        return self._grid_product(left, right, weights, scalar_only=True)

    def _grid_product(
        self, left: Any, right: Any, weights: Any, *, scalar_only: bool
    ) -> Any:
        if scalar_only or self._paired_projection:
            left_grid, right_grid = self._project_pair_in_one_transform(left, right)
        else:
            left_grid, right_grid = self._to_grid(left), self._to_grid(right)
        product = self._mix_branches(left_grid * right_grid, weights)
        return self._from_grid(product, scalar_only=scalar_only)

    def _parity_pair_grid(self, left: Any, right: Any) -> Any:
        """Project even and odd quadratic fields with one quadrature.

        Frame slots inherit degree parity. Even output rows analyze AA'+BB';
        odd output rows analyze AB'+BA', where A and B read even and odd inputs.
        """
        xp = array_api_compat.array_namespace(left, right)
        device = array_api_compat.device(left)
        channels = left.shape[-1] // self.n_frames
        n_batch, coeff_dim, n_focus, wide = left.shape
        slots = coeff_dim * self.n_frames
        shape = (n_batch, coeff_dim, n_focus, self.n_frames, channels)
        left = xp.reshape(
            xp.permute_dims(xp.reshape(left, shape), (0, 2, 1, 3, 4)),
            (n_batch, n_focus, slots, channels),
        )
        right = xp.reshape(
            xp.permute_dims(xp.reshape(right, shape), (0, 2, 1, 3, 4)),
            (n_batch, n_focus, slots, channels),
        )
        synthesis = xp_asarray_nodetach(xp, self._to_grid_mat, device=device)
        analysis = xp_asarray_nodetach(xp, self._from_grid_mat, device=device)
        order = xp_asarray_nodetach(xp, self._grid_order, device=device)
        even_index = order[: self._grid_even_count]
        odd_index = order[self._grid_even_count :]
        reads = []
        for index in (even_index, odd_index):
            matrix = xp.take(synthesis, index, axis=1)
            reads.append(
                (
                    xp_einsum("gp,nfpc->ngfc", matrix, xp.take(left, index, axis=2)),
                    xp_einsum("gp,nfpc->ngfc", matrix, xp.take(right, index, axis=2)),
                )
            )
        (a, ap), (b, bp) = reads
        even = xp_einsum(
            "pg,ngfc->nfpc", xp.take(analysis, even_index, axis=0), a * ap + b * bp
        )
        odd = xp_einsum(
            "pg,ngfc->nfpc", xp.take(analysis, odd_index, axis=0), a * bp + b * ap
        )
        restore = xp_asarray_nodetach(xp, self._grid_restore, device=device)
        out = xp.take(xp.concat([even, odd], axis=2), restore, axis=2)
        return xp.reshape(
            xp.permute_dims(
                xp.reshape(out, (n_batch, n_focus, coeff_dim, self.n_frames, channels)),
                (0, 2, 1, 3, 4),
            ),
            (n_batch, coeff_dim, n_focus, wide),
        )

    def _project_pair_in_one_transform(
        self,
        left: Any,
        right: Any,
    ) -> tuple[Any, Any]:
        """Project equally shaped coefficient operands with one linear transform."""
        xp = array_api_compat.array_namespace(left, right)
        width = left.shape[-1]
        frame_shape = (*left.shape[:3], self.n_frames, width // self.n_frames)
        paired = xp.concat(
            [xp.reshape(left, frame_shape), xp.reshape(right, frame_shape)], axis=-1
        )
        paired = xp.reshape(paired, (*left.shape[:3], 2 * width))
        return split_pair(self._to_grid(paired))

    def _to_grid(self, coeff: Any) -> Any:
        # Derive the per-frame width from the channel axis so empty batches
        # and widened operands (e.g. ``n_branches * C``) are both valid.
        xp = array_api_compat.array_namespace(coeff)
        n_batch, coeff_dim, n_focus, n_channels = coeff.shape
        n_channels //= self.n_frames
        coeff_view = xp.reshape(
            coeff, (n_batch, coeff_dim, n_focus, self.n_frames, n_channels)
        )
        to_grid = xp_asarray_nodetach(
            xp, self._to_grid_mat[...], device=array_api_compat.device(coeff)
        )
        to_grid = xp.astype(to_grid, coeff.dtype, copy=False)
        # einsum "gdk,ndfkc->ngfc" (with to_grid reshaped (G, D, K)) as a
        # broadcast batched matmul: the contracted (d, k) axes are flattened
        # (d outer, k inner) and to_grid is already stored as (G, D*K).
        # Keeping the node axis as the batch dimension avoids folding it
        # into the matrix product or materializing a five-axis contraction.
        coeff_dk = xp.permute_dims(coeff_view, (0, 1, 3, 2, 4))  # (N, D, K, F, C)
        coeff_flat = xp.reshape(
            coeff_dk, (n_batch, coeff_dim * self.n_frames, n_focus * n_channels)
        )
        out = xp_matmul(to_grid[None, ...], coeff_flat)  # (N, G, F*C)
        return xp.reshape(out, (n_batch, self._grid_size, n_focus, n_channels))

    def _from_grid(self, grid: Any, *, scalar_only: bool) -> Any:
        # Channel width is inferred to match the (possibly widened) grid field.
        xp = array_api_compat.array_namespace(grid)
        n_batch, _, n_focus, n_channels = grid.shape
        coeff_dim = 1 if scalar_only else self.projector.coeff_dim // self.n_frames
        from_grid = xp_asarray_nodetach(
            xp, self._from_grid_mat[...], device=array_api_compat.device(grid)
        )
        if scalar_only:
            from_grid = from_grid[: self.n_frames, :]
        from_grid = xp.astype(from_grid, grid.dtype, copy=False)
        # einsum "dkg,ngfc->ndfkc" (with from_grid reshaped (D, K, G)) as a
        # broadcast batched matmul, then a reshape to (N, D, F, K*C). from_grid
        # is already stored as (D*K, G); the matmul output is reshaped/permuted.
        grid_flat = xp.reshape(grid, (n_batch, self._grid_size, n_focus * n_channels))
        coeff = xp_matmul(from_grid[None, ...], grid_flat)  # (N, D*K, F*C)
        coeff = xp.reshape(
            coeff, (n_batch, coeff_dim, self.n_frames, n_focus, n_channels)
        )
        coeff = xp.permute_dims(coeff, (0, 1, 3, 2, 4))  # (N, D, F, K, C)
        return xp.reshape(
            coeff, (n_batch, coeff_dim, n_focus, self.n_frames * n_channels)
        )

    def _scalar_so3_product(self, left: Any, right: Any, weights: Any = None) -> Any:
        """Contract a quadratic SO(3) product directly to ``l=0, k=0``."""
        weight = self._scalar_product_weight
        if weight is None:
            raise RuntimeError("SO(3) scalar product weights are unavailable")
        xp = array_api_compat.array_namespace(left, right)
        weight = xp_asarray_nodetach(
            xp, weight[...], device=array_api_compat.device(left)
        )
        weight = xp.astype(weight, left.dtype, copy=False)
        n_batch, coeff_dim, n_focus, n_channels = left.shape
        frame_shape = (
            n_batch,
            coeff_dim,
            n_focus,
            self.n_frames,
            n_channels // self.n_frames,
        )
        left_view = xp.reshape(left, frame_shape)
        right_view = xp.reshape(right, frame_shape)
        scalar = xp.sum(
            left_view * weight[None, :, None, :, None] * right_view,
            axis=(1, 3),
        )
        return self._mix_branches(scalar[:, None, :, :], weights)

    def _to_ndfc(self, value: Any) -> Any:
        """Present every operand as (N, D, F, C)."""
        xp = array_api_compat.array_namespace(value)
        if self.layout == "ndfc":
            return value
        if self.layout == "nfdc":
            return xp.permute_dims(value, (0, 2, 1, 3))
        if self.layout == "fndc":
            return xp.permute_dims(value, (1, 2, 0, 3))
        n_batch, coeff_dim, n_channels = value.shape
        return xp.reshape(
            value, (n_batch, coeff_dim, self.n_focus, n_channels // self.n_focus)
        )

    def _restore_layout(self, value: Any) -> Any:
        xp = array_api_compat.array_namespace(value)
        if self.layout == "ndfc":
            return value
        if self.layout == "nfdc":
            return xp.permute_dims(value, (0, 2, 1, 3))
        if self.layout == "fndc":
            return xp.permute_dims(value, (2, 0, 1, 3))
        return xp.reshape(value, (*value.shape[:2], value.shape[2] * value.shape[3]))

    def _check_last_dim(
        self,
        value: Any,
        expected: int,
        name: str,
    ) -> None:
        if value.shape[-1] != expected:
            raise ValueError(
                f"`{name}` last dimension must be {expected}, got {value.shape[-1]}"
            )

    def _checkpoint_modules(self) -> tuple[str, ...]:
        """Return learned projections in portable checkpoint order."""
        grid = ("grid_op",) if self.op_type in {"mlp", "branch"} else ()
        return ("scalar_gate", *grid, "frame_expand", "frame_contract")

    def _variables(self) -> dict[str, Any]:
        """Collect weights keyed by PyTorch state-dict names."""
        variables = collect_module_variables(self, self._checkpoint_modules())
        if self.residual_scale is not None:
            variables["residual_scale"] = to_numpy_array(self.residual_scale)
        return variables

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Load weights keyed by PyTorch state-dict names."""
        restore_module_variables(self, variables, self._checkpoint_modules())
        if self.residual_scale is not None:
            restore_weights(self, variables, "residual_scale")

    def serialize(self) -> dict[str, Any]:
        """Serialize grid parameters with the projector quadrature settings."""
        return {
            "@class": self._record_name,
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "parity": self.parity,
                "mmax": self.projector.mmax,
                "channels": self.channels,
                "n_focus": self.n_focus,
                "mode": self.mode,
                "op_type": self.op_type,
                "precision": precision_name(self.precision),
                "layout": self.layout,
                **{
                    name: getattr(self.projector, name)
                    for name in self._quadrature_fields
                },
                "grid_branches": self.grid_branches,
                "residual_scale_init": self.residual_scale_init,
                "mlp_bias": self.mlp_bias,
                "experts": self.experts,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> BaseGridNet:
        """Rebuild a grid network from its portable record."""
        config, variables = read_layer_record(data, cls._record_name)
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    @property
    def _from_grid_t(self) -> torch.Tensor:
        """Expose the grid-major analysis as a view."""
        return self._from_grid_mat.mT

    @property
    def _paired_projection(self) -> bool:
        return self.training and self._combine_grid_projection


class S2GridNet(BaseGridNet):
    """Grid net using an S2 spherical-harmonic projector."""

    _record_name = "S2GridNet"
    _quadrature_fields = ("grid_resolution_list", "coefficient_layout", "grid_method")

    def __init__(
        self,
        *,
        lmax: int,
        parity: bool = False,
        mmax: int | None = None,
        channels: int,
        n_focus: int = 1,
        mode: GridNetMode,
        op_type: GridNetOp,
        precision: str = DEFAULT_PRECISION,
        layout: GridNetLayout,
        grid_resolution_list: list[int] | None = None,
        coefficient_layout: str = "packed",
        grid_method: str = "e3nn",
        grid_branches: int = 1,
        residual_scale_init: float | None = None,
        mlp_bias: bool = False,
        experts: Sequence[int] | None = None,
        trainable: bool,
        seed: int | list[int] | None = None,
    ) -> None:
        self._automatic_grid = grid_resolution_list is None
        projector = S2GridProjector(
            parity=parity,
            lmax=lmax,
            mmax=mmax,
            precision=precision,
            grid_resolution_list=grid_resolution_list,
            coefficient_layout=coefficient_layout,
            grid_method=grid_method,
        )
        super().__init__(
            projector=projector,
            parity=parity,
            channels=channels,
            n_focus=n_focus,
            mode=mode,
            op_type=op_type,
            precision=precision,
            layout=layout,
            mlp_bias=mlp_bias,
            trainable=trainable,
            grid_branches=grid_branches,
            residual_scale_init=residual_scale_init,
            experts=experts,
            seed=seed,
        )

    def _restore_quadrature(self, size: int) -> bool:
        """Reconstruct a stored edge grid before binding its projection matrices."""
        projector = self.projector
        if size == projector.grid_size:
            return False
        if projector.grid_method != "e3nn" or projector.coefficient_layout != "m_major":
            raise ValueError(f"Expected {projector.grid_size} grid points, got {size}.")
        phi, rest = divmod(size, projector.theta_resolution)
        if rest or phi not in (
            2 * projector.mmax + 4,
            resolve_s2_grid_resolution(projector.lmax, projector.mmax)[0],
        ):
            raise ValueError(f"Invalid azimuthal grid size for {size} points.")
        self.projector = S2GridProjector(
            parity=projector.parity,
            lmax=projector.lmax,
            mmax=projector.mmax,
            precision=projector.precision,
            grid_resolution_list=[phi, projector.theta_resolution],
            coefficient_layout=projector.coefficient_layout,
            grid_method=projector.grid_method,
        )
        return True

    def _variables(self) -> dict[str, Any]:
        """Record the sampling when the order admits two edge quadratures."""
        variables = super()._variables()
        p = self.projector
        if (
            p.grid_method == "e3nn"
            and p.coefficient_layout == "m_major"
            and p.mmax >= 4
        ):
            variables["projector.grid_size"] = np.asarray(p.grid_size, dtype=np.int64)
        return variables

    def _load_variables(self, variables: dict[str, Any]) -> None:
        p = self.projector
        if (
            self._automatic_grid
            and p.grid_method == "e3nn"
            and p.coefficient_layout == "m_major"
        ):
            # Flat descriptor records without a grid size use 2*mmax+4
            # azimuths. A standalone grid carries its own explicit resolution.
            size = variables.get(
                "projector.grid_size", (2 * p.mmax + 4) * p.theta_resolution
            )
            if self._restore_quadrature(int(size)):
                self._set_grid_projection()
        super()._load_variables(variables)

    @torch.inference_mode(False)
    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Bind the recorded automatic quadrature before loading its matrices."""
        matrix = state_dict.get(prefix + "projector.to_grid_mat")
        if self._automatic_grid and matrix is not None:
            target = self.projector.to_grid_mat
            if self._restore_quadrature(matrix.shape[0]):
                self.projector.to(target).train(self.training)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class SO3GridNet(BaseGridNet):
    """Grid net using a Wigner-D SO(3) projector with frame indices."""

    _record_name = "SO3GridNet"
    _quadrature_fields = ("kmax", "lebedev_precision", "coefficient_layout")

    def __init__(
        self,
        *,
        lmax: int,
        parity: bool = False,
        mmax: int | None = None,
        kmax: int = 1,
        channels: int,
        n_focus: int = 1,
        mode: GridNetMode,
        op_type: GridNetOp,
        precision: str = DEFAULT_PRECISION,
        layout: GridNetLayout,
        lebedev_precision: int | None = None,
        coefficient_layout: str = "packed",
        grid_branches: int = 1,
        residual_scale_init: float | None = None,
        mlp_bias: bool = False,
        experts: Sequence[int] | None = None,
        trainable: bool,
        seed: int | list[int] | None = None,
    ) -> None:
        projector = SO3GridProjector(
            lmax=lmax,
            mmax=mmax,
            kmax=kmax,
            precision=precision,
            lebedev_precision=lebedev_precision,
            coefficient_layout=coefficient_layout,
        )
        frame_expand = None
        frame_contract = None
        if mode.lower() == "cross":
            frame_expand = FrameExpand(
                lmax=lmax,
                mmax=projector.mmax,
                coefficient_layout=coefficient_layout,
                n_frames=projector.n_frames,
                channels=channels,
                precision=precision,
                trainable=trainable,
                seed=child_seed(seed, 4),
            )
            frame_contract = FrameContract(
                lmax=lmax,
                mmax=projector.mmax,
                coefficient_layout=coefficient_layout,
                n_frames=projector.n_frames,
                channels=channels,
                precision=precision,
                trainable=trainable,
                seed=child_seed(seed, 5),
            )
        super().__init__(
            projector=projector,
            parity=parity,
            channels=channels,
            n_focus=n_focus,
            mode=mode,
            op_type=op_type,
            precision=precision,
            layout=layout,
            mlp_bias=mlp_bias,
            trainable=trainable,
            grid_branches=grid_branches,
            frame_expand=frame_expand,
            frame_contract=frame_contract,
            residual_scale_init=residual_scale_init,
            experts=experts,
            seed=seed,
        )


def _refresh_grid_projection(module: Any, incompatible_keys: Any) -> None:
    """Restore projection tables and their kernel bindings from the checkpoint."""
    module._set_grid_projection()
