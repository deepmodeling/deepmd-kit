# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Interaction blocks for the DPA4/SeZM descriptor.

This module defines the SeZM interaction block that combines SO(2)
message passing, equivariant feed-forward subblocks, and optional
attention-residual history aggregation.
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

from deepmd.dpmodel.array_api import (
    NativeOP,
    to_numpy_array,
    xp_asarray_nodetach,
)
from deepmd.dpmodel.binding import (
    layers,
    module_list,
    parameter_list,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_promoted_dtype,
    precision_name,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from .attn_res import (
    DepthAttnRes,
    node_scalar,
)
from .ffn import (
    EquivariantFFN,
)
from .indexing import (
    get_so3_dim_of_lmax,
)
from .norm import (
    EquivariantRMSNorm,
)
from .so2 import (
    SO2Convolution,
)
from .utils import (
    parse_depth_attn_res,
)
from .variables import (
    collect_module_variables,
    restore_module_variables,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.nn.expert_route import (
        UnitRoute,
    )

    from .edge_cache import (
        EdgeCache,
    )


class SeZMInteractionBlock(NativeOP):
    """
    SeZM interaction block with SO(2) message passing and equivariant FFN stack.

    Branch order:
    1. SO(2) branch: optional pre-norm -> `SO2Convolution` -> optional post-norm.
    2. FFN branch: repeated subblocks of
       optional pre-norm -> `EquivariantFFN` -> optional post-norm.

    In the baseline path, outer residual shortcuts are applied around the SO(2)
    unit and each FFN subblock. In AttnRes paths, these shortcuts are replaced by
    selective depth-wise aggregation before each unit.

    `SO2Convolution` internally handles the real multi-focus expansion, so this
    block keeps a singleton-focus backbone layout `(N, D, 1, C)` at boundaries.

    Parameters
    ----------
    lmax
        Maximum message-passing spherical harmonic degree.
    node_lmax
        Maximum node representation degree. If None, equals `lmax`.
    mmax
        Maximum SO(2) order (|m|) mixed inside SO(2) convolution.
    kmax
        Maximum Wigner-D frame order (|k|) used by SO(3) grid branches.
    channels
        Total channels per (l, m) coefficient.
    n_focus
        Number of multi-focus streams used only by the internal SO(2) branch.
    focus_dim
        Hidden width per focus stream used inside the SO(2) branch.
        ``focus_dim=0`` means using ``channels``.
    focus_compete
        If True, enable cross-focus softmax competition in SO(2) convolution.
    focus_norm
        If True, RMS-normalize the cross-focus competition scalars before the
        softmax. The envelope suppresses each aggregated message at the
        cutoff independently of the focus scores.
    so2_norm
        If True, apply intermediate ReducedEquivariantRMSNorm between SO(2) mixing layers.
        When False (default), no normalization is applied between layers.
    mixing_layers
        Number of learnable edge mixing layers. With zero layers the SO(2)
        path skips rotations only for ``radial_so2_mode="none"`` without a
        node-wise grid product. The Cartesian path retains one tensor product.
    so2_attn_res
        Depth-wise attention residual mode across the internal SO(2) layer
        history. Must be one of ``"none"``, ``"independent"``, or
        ``"dependent"``.
    radial_so2_mode
        Dynamic radial degree mixer mode inside SO(2) convolution. ``"none"``
        applies elementwise radial modulation, ``"degree"`` uses a
        channel-shared edge-conditioned cross-degree kernel, and
        ``"degree_channel"`` uses a per-channel cross-degree kernel.
    radial_so2_rank
        Low-rank channel factorization rank for
        ``radial_so2_mode="degree_channel"``. ``0`` uses the full
        per-channel dynamic degree kernel.
    edge_cartesian
        If True, replace the per-edge SO(2) rotation-frame tensor product inside
        ``SO2Convolution`` with the global-frame Cartesian rank-2 tensor
        product. Requires ``lmax`` in ``{1, 2}``.
    node_cartesian
        Per-node global-frame Cartesian rank-2 tensor product on the aggregated
        message inside ``SO2Convolution``, configured by a ``"<mode>:<layers>"``
        string (``mode`` is ``"default"`` or ``"parity"``); a bare integer ``N``
        is shorthand for ``"default:N"``, and ``"none"`` disables it. Requires
        ``lmax`` in ``{1, 2}`` and is orthogonal to ``edge_cartesian``.
    n_atten_head
        Number of attention heads when aggregating messages in SO(2) convolution.
        0 means no attention is used; >0 enables envelope-gated grouped softmax
        attention with output-side head gate.
    atten_null_mass
        Initial null mass of the attention denominator, or ``None`` for a null
        mass of about one (see ``SO2Convolution``).
    atten_f_mix
        If True, merge SO(2) focus streams into one attention stream after
        rotate-back. This gives each attention head access to the full
        multi-focus hidden width.
    atten_v_proj
        If True, apply an explicit degree-aware value projection inside SO(2)
        attention.
    atten_o_proj
        If True, apply an explicit degree-aware output projection inside SO(2)
        attention.
    so2_pre_norm
        If True, apply pre-norm before SO(2) convolution.
    so2_post_norm
        If True, apply post-norm on SO(2) output before the residual add.
    so2_post_norm_eps
        Variance floor for the SO(2) post-norm. A value of ``1`` preserves small
        residual messages instead of amplifying them by ``1/sqrt(eps)``. Other
        normalization sites retain their own RMSNorm floors.
    ffn_pre_norm
        If True, apply pre-norm before each FFN subblock.
    ffn_post_norm
        If True, apply post-norm on each FFN subblock output before the residual add.
    ffn_neurons
        Hidden dimension for each FFN subblock.
    node_wise_grid_mlp
        If True, select the polynomial grid MLP operation for the SO(2)
        convolution node-wise cross-grid path.
    node_wise_grid_branch
        Number of scalar-routed polynomial product branches for the node-wise
        cross-grid path. ``0`` disables branch mixing; positive values take
        precedence over ``node_wise_grid_mlp``.
    message_node_grid_mlp
        If True, select the polynomial grid MLP operation for the SO(2)
        convolution message-node cross-grid path.
    message_node_grid_branch
        Number of scalar-routed polynomial product branches for the
        message-node cross-grid path. ``0`` disables branch mixing; positive
        values take precedence over ``message_node_grid_mlp``.
    ffn_grid_mlp
        If True, select the polynomial grid MLP operation for the
        block-internal FFN grid path.
    ffn_grid_branch
        Number of scalar-routed polynomial product branches for the FFN grid
        path. ``0`` disables branch mixing; positive values take precedence
        over ``ffn_grid_mlp``.
    ffn_blocks
        Number of FFN subblocks per block.
    layer_scale
        If True, apply learnable LayerScale (init 1e-3) on residual branches:
        - SO(2) branch: per-focus-channel scales `(n_focus, focus_dim)`
          on each SO(2) mixing layer.
        - FFN branch: per-channel scales `(channels,)` on each FFN subblock.
    full_attn_res
        Descriptor-level full attention residual mode for this block wrapper.
        When enabled, the block uses external unit history to build the SO(2)
        input and the input of each FFN unit.
    block_attn_res
        Descriptor-level block attention residual mode for this block wrapper.
        When enabled, the block uses external block history plus an intra-block
        partial sum to build the SO(2) input and the input of each FFN unit.
    so2_s2_activation
        If True, enable the merged scalar/grid SwiGLU-S2 activation in the SO(2)
        branch.
    node_wise_s2
        If True, enable the edge-local source-destination S2 product branch in
        the SO(2) convolution.
    node_wise_so3
        If True, enable the corresponding edge-local SO(3) Wigner-D grid branch
        in the SO(2) convolution.
    message_node_s2
        If True, enable the post-aggregation message-node S2 product branch in
        the SO(2) convolution.
    message_node_so3
        If True, enable the corresponding post-aggregation SO(3) Wigner-D grid
        branch in the SO(2) convolution.
    ffn_s2_activation
        If True, enable the merged scalar/grid SwiGLU-S2 activation in the
        default FFN activation path.
    ffn_so3_grid
        If True, use the SO(3) Wigner-D grid in the block-internal FFN. This
        takes precedence over ``ffn_s2_activation``.
    so2_lebedev_quadrature
        If True, use Lebedev quadrature for the SO(2) S2 activation projector.
    ffn_lebedev_quadrature
        If True, use Lebedev quadrature for the FFN S2 activation projector.
    so2_activation_function
        Activation function for the block-internal SO(2) l=0 gated activation
        path when ``so2_s2_activation=False``.
    ffn_activation_function
        Activation function for the block-internal FFN l=0 components.
    ffn_glu_activation
        If True, use GLU-style gating in the block-internal FFN
        (e.g., silu -> swiglu, gelu -> geglu).
    mlp_bias
        Whether to use bias in equivariant layers. Controls:
        - SO3Linear: l=0 bias
        - SO2Linear: l=0 bias
        - GatedActivation: gate linear bias
    eps
        Small epsilon for numerical stability.
    precision
        Parameter precision.
    experts
        Number of experts and of element increments ``(n_experts, n_elements)``
        of the maps of every FFN subblock (see
        :class:`~deepmd.dpmodel.nn.expert_linear.ExpertWeights`); None
        builds plain subblocks. Every subblock is a unit of the route with
        coefficients of its own.
    seed
        Random seed for weight initialization.
    trainable
        Whether parameters are trainable.
    """

    _equivariant_norm_cls = EquivariantRMSNorm
    _convolution_cls = SO2Convolution
    _ffn_cls = EquivariantFFN
    _depth_attention_cls = DepthAttnRes

    def __init__(
        self,
        *,
        lmax: int,
        node_lmax: int | None = None,
        mmax: int | None = None,
        parity: bool = False,
        kmax: int = 1,
        channels: int,
        n_focus: int = 1,
        focus_dim: int = 0,
        focus_compete: bool = True,
        focus_norm: bool = True,
        so2_norm: bool = False,
        mixing_layers: int = 4,
        so2_attn_res: str = "none",
        radial_so2_mode: str = "none",
        radial_so2_rank: int = 0,
        edge_cartesian: bool = False,
        node_cartesian: str | int = "none",
        n_atten_head: int = 1,
        atten_null_mass: float | None = None,
        atten_f_mix: bool = False,
        atten_v_proj: bool = False,
        atten_o_proj: bool = False,
        so2_pre_norm: bool = True,
        so2_post_norm: bool = False,
        so2_post_norm_eps: float = 1e-5,
        ffn_pre_norm: bool = True,
        ffn_post_norm: bool = False,
        ffn_neurons: int = 96,
        node_wise_grid_mlp: bool = False,
        node_wise_grid_branch: int = 0,
        message_node_grid_mlp: bool = False,
        message_node_grid_branch: int = 0,
        ffn_grid_mlp: bool = False,
        ffn_grid_branch: int = 0,
        ffn_blocks: int = 1,
        layer_scale: bool = False,
        full_attn_res: str = "none",
        block_attn_res: str = "none",
        so2_s2_activation: bool = False,
        node_wise_s2: bool = False,
        node_wise_so3: bool = False,
        message_node_s2: bool = False,
        message_node_so3: bool = False,
        ffn_s2_activation: bool = False,
        ffn_so3_grid: bool = False,
        so2_lebedev_quadrature: bool = False,
        ffn_lebedev_quadrature: bool = False,
        so2_activation_function: str = "silu",
        ffn_activation_function: str,
        ffn_glu_activation: bool = True,
        mlp_bias: bool = False,
        eps: float = 1e-7,
        precision: str = DEFAULT_PRECISION,
        experts: Sequence[int] | None = None,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        self.trainable = bool(trainable)
        self.parity = bool(parity)
        self.experts = None if experts is None else [int(n) for n in experts]
        self.lmax = int(lmax)
        self.node_lmax = self.lmax if node_lmax is None else int(node_lmax)
        if self.node_lmax < self.lmax:
            raise ValueError("`node_lmax` must be >= `lmax`")
        self.mp_ebed_dim = get_so3_dim_of_lmax(self.lmax)
        self.node_ebed_dim = get_so3_dim_of_lmax(self.node_lmax)
        self.kmax = int(kmax)
        self.channels = int(channels)
        self.so2_pre_norm = bool(so2_pre_norm)
        self.so2_post_norm = bool(so2_post_norm)
        self.so2_post_norm_eps = float(so2_post_norm_eps)
        self.ffn_pre_norm = bool(ffn_pre_norm)
        self.ffn_post_norm = bool(ffn_post_norm)
        self.ffn_neurons = int(ffn_neurons)
        self.ffn_grid_mlp = bool(ffn_grid_mlp)
        self.ffn_grid_branch = int(ffn_grid_branch)
        self.ffn_blocks = int(ffn_blocks)
        if self.ffn_blocks < 1:
            raise ValueError("`ffn_blocks` must be >= 1")
        self.layer_scale = bool(layer_scale)
        self.full_attn_res_mode, self.block_attn_res_mode = parse_depth_attn_res(
            full_attn_res, block_attn_res
        )
        self.use_full_attn_res = self.full_attn_res_mode != "none"
        self.use_block_attn_res = self.block_attn_res_mode != "none"
        self.ffn_s2_activation = bool(ffn_s2_activation)
        self.ffn_so3_grid = bool(ffn_so3_grid)
        self.ffn_lebedev_quadrature = bool(ffn_lebedev_quadrature)
        self.ffn_activation_function = str(ffn_activation_function)
        self.ffn_glu_activation = bool(ffn_glu_activation)
        self.mlp_bias = bool(mlp_bias)
        self.eps = float(eps)
        self.precision = precision
        self.compute_precision = np.dtype(
            get_promoted_dtype(PRECISION_DICT[self.precision])
        ).name

        # === Step 0. Split deterministic seeds at the block top-level ===
        seed_so2_conv = child_seed(seed, 0)
        seed_ffn = child_seed(seed, 1)
        seed_full_attn = child_seed(seed, 2)
        seed_block_attn = child_seed(seed, 3)

        # === Step 1. SO(2) convolution branch norms ===
        self.pre_so2_norm = self._residual_norm(self.so2_pre_norm, self.lmax)
        self.post_so2_norm = self._residual_norm(
            self.so2_post_norm, self.lmax, eps=self.so2_post_norm_eps
        )

        self.so2_conv = self._convolution_cls(
            parity=self.parity,
            lmax=self.lmax,
            mmax=mmax,
            kmax=self.kmax,
            channels=self.channels,
            n_focus=n_focus,
            focus_dim=focus_dim,
            focus_compete=focus_compete,
            focus_norm=focus_norm,
            so2_norm=so2_norm,
            mixing_layers=mixing_layers,
            so2_attn_res=so2_attn_res,
            radial_so2_mode=radial_so2_mode,
            radial_so2_rank=radial_so2_rank,
            edge_cartesian=edge_cartesian,
            node_cartesian=node_cartesian,
            layer_scale=self.layer_scale,
            n_atten_head=n_atten_head,
            atten_null_mass=atten_null_mass,
            atten_f_mix=atten_f_mix,
            atten_v_proj=atten_v_proj,
            atten_o_proj=atten_o_proj,
            s2_activation=so2_s2_activation,
            node_wise_grid_mlp=node_wise_grid_mlp,
            node_wise_grid_branch=node_wise_grid_branch,
            message_node_grid_mlp=message_node_grid_mlp,
            message_node_grid_branch=message_node_grid_branch,
            node_wise_s2=node_wise_s2,
            node_wise_so3=node_wise_so3,
            message_node_s2=message_node_s2,
            message_node_so3=message_node_so3,
            lebedev_quadrature=so2_lebedev_quadrature,
            activation_function=so2_activation_function,
            mlp_bias=self.mlp_bias,
            eps=self.eps,
            precision=precision,
            seed=seed_so2_conv,
            trainable=trainable,
        )

        # === Step 2. FFN subblock sequence ===
        pre_ffn_norms: list[NativeOP] = []
        post_ffn_norms: list[NativeOP] = []
        ffns: list[EquivariantFFN] = []

        for i in range(self.ffn_blocks):
            pre_ffn_norms.append(self._residual_norm(self.ffn_pre_norm, self.node_lmax))
            post_ffn_norms.append(
                self._residual_norm(self.ffn_post_norm, self.node_lmax)
            )
            ffns.append(
                self._ffn_cls(
                    parity=self.parity,
                    lmax=self.node_lmax,
                    channels=self.channels,
                    hidden_channels=ffn_neurons,
                    kmax=self.kmax,
                    grid_mlp=self.ffn_grid_mlp,
                    grid_branch=self.ffn_grid_branch,
                    precision=precision,
                    s2_activation=self.ffn_s2_activation,
                    ffn_so3_grid=self.ffn_so3_grid,
                    lebedev_quadrature=self.ffn_lebedev_quadrature,
                    activation_function=self.ffn_activation_function,
                    glu_activation=self.ffn_glu_activation,
                    mlp_bias=self.mlp_bias,
                    experts=self.experts,
                    trainable=trainable,
                    seed=child_seed(seed_ffn, i),
                )
            )

        self.pre_ffn_norms = module_list(self, pre_ffn_norms)
        self.post_ffn_norms = module_list(self, post_ffn_norms)
        self.ffns = module_list(self, ffns)

        # Optional per-channel LayerScale on each FFN residual branch
        if self.layer_scale:
            scales = [
                np.full(self.channels, 1e-3, dtype=PRECISION_DICT[self.precision])
                for _ in range(self.ffn_blocks)
            ]
            self.adam_ffn_layer_scales = parameter_list(
                self, scales, trainable=trainable
            )
        else:
            self.adam_ffn_layer_scales = None

        # === Step 3. Depth attention before the convolution and each FFN ===
        self.full_attn_res_so2, self.full_attn_res_ffns = self._depth_attention(
            self.full_attn_res_mode, seed_full_attn
        )
        self.block_attn_res_so2, self.block_attn_res_ffns = self._depth_attention(
            self.block_attn_res_mode, seed_block_attn
        )

    def _residual_norm(self, enabled: bool, lmax: int, eps: float = 1e-5) -> NativeOP:
        if not enabled:
            return layers(self).Identity()
        return self._equivariant_norm_cls(
            lmax,
            self.channels,
            n_focus=1,
            eps=eps,
            precision=self.compute_precision,
            trainable=self.trainable,
        )

    def _depth_attention(
        self, mode: str, seed: int | list[int] | None
    ) -> tuple[DepthAttnRes | None, Sequence[DepthAttnRes] | None]:
        if mode == "none":
            return None, None
        projections = [
            self._depth_attention_cls(
                channels=self.channels,
                input_dependent=mode == "dependent",
                eps=self.eps,
                bias=self.mlp_bias,
                precision=self.compute_precision,
                trainable=self.trainable,
                seed=child_seed(seed, i),
            )
            for i in range(self.ffn_blocks + 1)
        ]
        return projections[0], module_list(self, projections[1:])

    def call(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        unit_history: list[Array] | None = None,
        comm_dict: dict[str, Array] | None = None,
        ffn_routes: Sequence[UnitRoute] | None = None,
    ) -> tuple[Array, list[Array]]:
        """
        Parameters
        ----------
        x
            Features with shape `(N, D, 1, C)`.
        edge_cache
            Edge cache.
        radial_feat
            Per-edge radial features with shape (E, lmax+1, C).
        unit_history
            Optional truncated depth history in canonical node layout. When
            `full_attn_res != "none"`, it is interpreted as completed unit
            history. When `block_attn_res != "none"`, it is interpreted as
            completed block history.
        comm_dict
            Border-exchange tensors for parallel (LAMMPS multi-rank) inference.
            When provided, the SO(2) convolution input has its ghost rows
            refreshed from owner ranks; the depth-attention history may carry
            stale ghost rows because the exchange happens at the convolution
            input, after the (per-node) aggregation that consumes it.
        ffn_routes
            Route of the nodes for every FFN subblock; required with
            ``experts``.

        Returns
        -------
        tuple[Array, list[Array]]
            Block output and the additions to the depth history. Full
            attention records the convolution and each FFN update. Block
            attention records their sum. Residual shortcuts need no history.
        """
        if not self.use_full_attn_res and not self.use_block_attn_res:
            x = x + self._run_so2_unit(x, edge_cache, radial_feat, comm_dict)
            for i in range(self.ffn_blocks):
                route = None if ffn_routes is None else ffn_routes[i]
                x = x + self._run_ffn_unit(x, i, route)
            return x, []

        if self.use_full_attn_res:
            attention = self.full_attn_res_so2
            ffn_attention = self.full_attn_res_ffns
        else:
            attention = self.block_attn_res_so2
            ffn_attention = self.block_attn_res_ffns
        source = attention(
            sources=unit_history, scalar_extractor=node_scalar, current_x=x
        )
        x = self._run_so2_unit(source, edge_cache, radial_feat, comm_dict)
        # Unit attention extends the history after each update. Block
        # attention keeps a running sum in its single unfinished entry.
        history = [*unit_history, x]
        for i, layer in enumerate(ffn_attention):
            source = layer(sources=history, scalar_extractor=node_scalar, current_x=x)
            route = None if ffn_routes is None else ffn_routes[i]
            x = self._run_ffn_unit(source, i, route)
            if self.use_full_attn_res:
                history.append(x)
            else:
                history[-1] = history[-1] + x
        return x, history[len(unit_history) :]

    def _exchange_features(self, x: Array, comm_dict: dict[str, Array]) -> Array:
        """Copy global-basis coefficients row by row to preserve equivariance."""
        raise NotImplementedError(
            "Multi-rank feature exchange requires the PyTorch execution backend."
        )

    def _run_so2_unit(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        comm_dict: dict[str, Array] | None = None,
    ) -> Array:
        """Project both endpoints and exchange the source halo before convolution."""
        pre = x if self.node_lmax == self.lmax else x[:, : self.mp_ebed_dim, :, :]
        if self.so2_pre_norm:
            pre = self.pre_so2_norm(pre)
        source, edge_cache = self.so2_conv.project_endpoints(pre, edge_cache)
        if comm_dict is not None:
            source = self._exchange_features(source, comm_dict)
        return self._run_projected_so2(source, edge_cache, radial_feat)

    def _run_projected_so2(
        self, source: Array, edge_cache: EdgeCache, radial_feat: Array
    ) -> Array:
        """Apply the convolution to the projected node features."""
        xp = array_api_compat.array_namespace(source)
        update = self.so2_conv(source, edge_cache, radial_feat)
        update = update[:, :, None, :]
        if self.so2_post_norm:
            update = self.post_so2_norm(update)
        if self.node_lmax == self.lmax:
            return update
        padding = xp.zeros(
            (source.shape[0], self.node_ebed_dim - self.mp_ebed_dim, 1, self.channels),
            dtype=update.dtype,
            device=array_api_compat.device(update),
        )
        return xp.concat([update, padding], axis=1)

    def _run_ffn_unit(
        self,
        x: Array,
        unit_idx: int,
        route: UnitRoute | None = None,
    ) -> Array:
        """
        Run one FFN subblock without the outer unit-level residual shortcut.

        Parameters
        ----------
        x
            Canonical node features with shape `(N, D, 1, C)`.
        unit_idx
            FFN subblock index.
        route
            Route of the nodes for the subblock; required with ``experts``.

        Returns
        -------
        Array
            FFN unit output with shape `(N, D, 1, C)`.
        """
        x_pre = self.pre_ffn_norms[unit_idx](x)
        y: Array = self.ffns[unit_idx](x_pre, route)
        y = self.post_ffn_norms[unit_idx](y)
        if self.layer_scale:
            xp = array_api_compat.array_namespace(x)
            device = array_api_compat.device(x)
            y = y * xp_asarray_nodetach(
                xp, self.adam_ffn_layer_scales[unit_idx][...], device=device
            )
        return y

    _CONV_MODULES = ("pre_so2_norm", "post_so2_norm", "so2_conv")
    _FFN_LISTS = ("ffns", "pre_ffn_norms", "post_ffn_norms")
    _ATTENTION_MODULES = ("full_attn_res_so2", "block_attn_res_so2")
    _ATTENTION_LISTS = ("full_attn_res_ffns", "block_attn_res_ffns")

    def _variables(self) -> dict[str, np.ndarray]:
        variables = collect_module_variables(self, self._CONV_MODULES, self._FFN_LISTS)
        if self.adam_ffn_layer_scales is not None:
            for i, scale in enumerate(self.adam_ffn_layer_scales):
                variables[f"adam_ffn_layer_scales.{i}"] = to_numpy_array(scale)
        variables.update(
            collect_module_variables(
                self, self._ATTENTION_MODULES, self._ATTENTION_LISTS
            )
        )
        return variables

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        restore_module_variables(self, variables, self._CONV_MODULES, self._FFN_LISTS)
        if self.adam_ffn_layer_scales is not None:
            scales = [
                np.asarray(
                    variables[f"adam_ffn_layer_scales.{i}"],
                    dtype=PRECISION_DICT[self.precision],
                )
                for i in range(self.ffn_blocks)
            ]
            self.adam_ffn_layer_scales = parameter_list(
                self, scales, trainable=self.trainable
            )
        restore_module_variables(
            self, variables, self._ATTENTION_MODULES, self._ATTENTION_LISTS
        )

    def serialize(self) -> dict[str, Any]:
        """Store a standalone block with its construction settings and flat variables."""
        return {
            "@class": "SeZMInteractionBlock",
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "parity": self.parity,
                "node_lmax": self.node_lmax,
                "mmax": self.so2_conv.mmax,
                "kmax": self.kmax,
                "channels": self.channels,
                "n_focus": self.so2_conv.n_focus,
                "focus_dim": self.so2_conv.focus_dim,
                "focus_compete": self.so2_conv.focus_compete,
                "focus_norm": self.so2_conv.focus_norm,
                "so2_norm": self.so2_conv.so2_norm,
                "mixing_layers": self.so2_conv.mixing_layers,
                "so2_attn_res": self.so2_conv.so2_attn_res_mode,
                "radial_so2_mode": self.so2_conv.radial_so2_mode,
                "radial_so2_rank": self.so2_conv.radial_so2_rank,
                "edge_cartesian": self.so2_conv.edge_cartesian,
                "node_cartesian": self.so2_conv.node_cartesian,
                "n_atten_head": self.so2_conv.n_atten_head,
                "atten_f_mix": self.so2_conv.atten_f_mix,
                "atten_v_proj": self.so2_conv.use_atten_v_proj,
                "atten_o_proj": self.so2_conv.use_atten_o_proj,
                "so2_pre_norm": self.so2_pre_norm,
                "so2_post_norm": self.so2_post_norm,
                "so2_post_norm_eps": self.so2_post_norm_eps,
                "ffn_pre_norm": self.ffn_pre_norm,
                "ffn_post_norm": self.ffn_post_norm,
                "ffn_neurons": self.ffn_neurons,
                "node_wise_grid_mlp": self.so2_conv.node_wise_grid_mlp,
                "node_wise_grid_branch": self.so2_conv.node_wise_grid_branch,
                "message_node_grid_mlp": self.so2_conv.message_node_grid_mlp,
                "message_node_grid_branch": self.so2_conv.message_node_grid_branch,
                "ffn_grid_mlp": self.ffn_grid_mlp,
                "ffn_grid_branch": self.ffn_grid_branch,
                "ffn_blocks": self.ffn_blocks,
                "full_attn_res": self.full_attn_res_mode,
                "block_attn_res": self.block_attn_res_mode,
                "so2_s2_activation": self.so2_conv.s2_activation,
                "node_wise_s2": self.so2_conv.node_wise_s2,
                "node_wise_so3": self.so2_conv.node_wise_so3,
                "message_node_s2": self.so2_conv.message_node_s2,
                "message_node_so3": self.so2_conv.message_node_so3,
                "ffn_s2_activation": self.ffn_s2_activation,
                "ffn_so3_grid": self.ffn_so3_grid,
                "so2_lebedev_quadrature": self.so2_conv.lebedev_quadrature,
                "ffn_lebedev_quadrature": self.ffn_lebedev_quadrature,
                "so2_activation_function": self.so2_conv.activation_function,
                "ffn_activation_function": self.ffn_activation_function,
                "ffn_glu_activation": self.ffn_glu_activation,
                "mlp_bias": self.mlp_bias,
                "layer_scale": self.layer_scale,
                "eps": self.eps,
                "precision": precision_name(self.precision),
                "experts": self.experts,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SeZMInteractionBlock:
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "SeZMInteractionBlock":
            raise ValueError(f"Invalid class for SeZMInteractionBlock: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        config = data.pop("config")
        variables = data.pop("@variables")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj
