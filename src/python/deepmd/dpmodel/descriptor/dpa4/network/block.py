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

import dataclasses
from contextvars import (
    copy_context,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np
import torch
from torch.nn import (
    ModuleList,
)
from torch.utils.checkpoint import (
    checkpoint,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_promoted_dtype,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.depth_attention import (
    DepthAttnRes,
    node_scalar,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    get_so3_dim_of_lmax,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.norm import (
    EquivariantRMSNorm,
)
from deepmd.dpmodel.descriptor.dpa4.network.ffn import (
    EquivariantFFN,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    ARRAY_FUNCTIONS,
    DPA4Functions,
)
from deepmd.dpmodel.nn.experts.configuration import (
    expert_counts,
)
from deepmd.dpmodel.nn.layers.network import (
    Identity,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    parameter_list,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    collect_module_variables,
    restore_module_variables,
    restore_parameter_list,
)
from deepmd.dpmodel.options.descriptor.dpa4 import (
    parse_depth_attn_res,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )

    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        RowExchange,
    )
    from deepmd.dpmodel.nn.experts.routing import (
        UnitRoute,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def _checkpoint(operation: Callable[..., torch.Tensor], *inputs: Any) -> torch.Tensor:
    """Recompute under the forward call's device and derivative policies."""
    context = copy_context()

    def run(*args: Any) -> torch.Tensor:
        # The caller may differentiate after leaving the evaluation scope.
        # A fresh context permits independent pullbacks on a retained graph.
        return context.copy().run(operation, *args)

    return checkpoint(run, *inputs, use_reentrant=False, preserve_rng_state=True)


class SeZMInteractionBlock(Module):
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

    The descriptor owns the interaction schedule and the construction
    settings. Each block records only the variables of its active units.
    """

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
        super().__init__()
        self.trainable = bool(trainable)
        self.experts = None if experts is None else expert_counts(experts)
        self.lmax = int(lmax)
        self.node_lmax = self.lmax if node_lmax is None else int(node_lmax)
        if self.node_lmax < self.lmax:
            raise ValueError("`node_lmax` must be >= `lmax`")
        self.mp_ebed_dim = get_so3_dim_of_lmax(self.lmax)
        self.node_ebed_dim = get_so3_dim_of_lmax(self.node_lmax)
        self.channels = int(channels)
        self.so2_pre_norm = bool(so2_pre_norm)
        self.so2_post_norm = bool(so2_post_norm)
        self.ffn_blocks = int(ffn_blocks)
        if self.ffn_blocks < 1:
            raise ValueError("`ffn_blocks` must be >= 1")
        self.layer_scale = bool(layer_scale)
        self.full_attn_res_mode, self.block_attn_res_mode = parse_depth_attn_res(
            full_attn_res, block_attn_res
        )
        self.use_full_attn_res = self.full_attn_res_mode != "none"
        self.use_block_attn_res = self.block_attn_res_mode != "none"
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
            self.so2_post_norm, self.lmax, eps=so2_post_norm_eps
        )

        self.so2_conv = SO2Convolution(
            parity=parity,
            lmax=self.lmax,
            mmax=mmax,
            kmax=kmax,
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
        pre_ffn_norms: list[Module] = []
        post_ffn_norms: list[Module] = []
        ffns: list[EquivariantFFN] = []

        for i in range(self.ffn_blocks):
            pre_ffn_norms.append(self._residual_norm(ffn_pre_norm, self.node_lmax))
            post_ffn_norms.append(self._residual_norm(ffn_post_norm, self.node_lmax))
            ffns.append(
                EquivariantFFN(
                    parity=parity,
                    lmax=self.node_lmax,
                    channels=self.channels,
                    hidden_channels=ffn_neurons,
                    kmax=kmax,
                    grid_mlp=ffn_grid_mlp,
                    grid_branch=ffn_grid_branch,
                    precision=precision,
                    s2_activation=ffn_s2_activation,
                    ffn_so3_grid=ffn_so3_grid,
                    lebedev_quadrature=ffn_lebedev_quadrature,
                    activation_function=ffn_activation_function,
                    glu_activation=ffn_glu_activation,
                    mlp_bias=self.mlp_bias,
                    experts=self.experts,
                    trainable=trainable,
                    seed=child_seed(seed_ffn, i),
                )
            )

        self.pre_ffn_norms = ModuleList(pre_ffn_norms)
        self.post_ffn_norms = ModuleList(post_ffn_norms)
        self.ffns = ModuleList(ffns)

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

    def _residual_norm(self, enabled: bool, lmax: int, eps: float = 1e-5) -> Module:
        if not enabled:
            return Identity()
        return EquivariantRMSNorm(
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
            DepthAttnRes(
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
        return projections[0], ModuleList(projections[1:])

    def call(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        unit_history: list[Array] | None = None,
        comm_dict: RowExchange | None = None,
        ffn_routes: Sequence[UnitRoute] | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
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
            x = x + self._run_so2_unit(
                x, edge_cache, radial_feat, comm_dict, functions=functions
            )
            for i in range(self.ffn_blocks):
                route = None if ffn_routes is None else ffn_routes[i]
                x = x + self._run_ffn_unit(x, i, route, functions=functions)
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
        x = self._run_so2_unit(
            source, edge_cache, radial_feat, comm_dict, functions=functions
        )
        # Unit attention extends the history after each update. Block
        # attention keeps a running sum in its single unfinished entry.
        history = [*unit_history, x]
        for i, layer in enumerate(ffn_attention):
            source = layer(sources=history, scalar_extractor=node_scalar, current_x=x)
            route = None if ffn_routes is None else ffn_routes[i]
            x = self._run_ffn_unit(source, i, route, functions=functions)
            if self.use_full_attn_res:
                history.append(x)
            else:
                history[-1] = history[-1] + x
        return x, history[len(unit_history) :]

    def _exchange_features(
        self,
        x: torch.Tensor,
        comm_dict: RowExchange,
        *,
        key: torch.Tensor | None = None,
        accumulation_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Read values and optional keys as a single physical row."""
        rows = x.flatten(start_dim=1)
        width = rows.shape[1]
        if key is not None:
            rows = torch.cat((rows, key.flatten(1)), dim=1)
        if rows.dtype in (torch.float16, torch.bfloat16):
            rows = rows.float()
        halo = comm_dict.exchange(
            rows.contiguous(), accumulation_dtype=accumulation_dtype
        )
        return (
            halo[:, :width].reshape(x.shape),
            None if key is None else halo[:, width:].reshape(key.shape),
        )

    def _exchange_endpoints(
        self, source: torch.Tensor, edge_cache: EdgeCache, comm_dict: RowExchange
    ) -> tuple[torch.Tensor, EdgeCache]:
        conv = self.so2_conv
        refresh = conv.needs_refreshed_input()
        # As in the local convolution, the gate and Q/K share a scalar
        # view made before the message gather. All key adjoints return
        # to that row before differentiation through the Q/K norm.
        key = None
        if conv.n_atten_head:
            scalar = source[:, :, 0, :][:, 0, :]
            if refresh:
                key = conv.source_key(scalar)
            else:
                query, key = conv.attention_qk(scalar)
        values, keys = self._exchange_features(
            source, comm_dict, key=key, accumulation_dtype=edge_cache.accumulation_dtype
        )
        if refresh:
            return values.to(source.dtype).contiguous(), edge_cache
        return source, dataclasses.replace(
            edge_cache,
            source_message=values[:, :, 0, :],
            attention=None if keys is None else (scalar, query, keys),
        )

    def _run_so2_unit(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        comm_dict: RowExchange | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """Project both endpoints and exchange the source halo before convolution."""
        pre = x if self.node_lmax == self.lmax else x[:, : self.mp_ebed_dim, :, :]
        if self.so2_pre_norm:
            pre = functions.apply(self.pre_so2_norm, pre)
        source, edge_cache = self.so2_conv.project_endpoints(pre, edge_cache)
        if comm_dict is not None:
            source, edge_cache = self._exchange_endpoints(source, edge_cache, comm_dict)
        return self._run_projected_so2(
            source, edge_cache, radial_feat, functions=functions
        )

    def _projected_so2(
        self,
        source: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """Apply the convolution to the projected node features."""
        xp = array_api_compat.array_namespace(source)
        update = self.so2_conv(source, edge_cache, radial_feat, functions=functions)
        update = update[:, :, None, :]
        if self.so2_post_norm:
            update = functions.apply(self.post_so2_norm, update)
        if self.node_lmax == self.lmax:
            return update
        padding = xp.zeros(
            (source.shape[0], self.node_ebed_dim - self.mp_ebed_dim, 1, self.channels),
            dtype=update.dtype,
            device=update.device,
        )
        return xp.concat([update, padding], axis=1)

    def _ffn_unit(
        self,
        x: Array,
        unit_idx: int,
        route: UnitRoute | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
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
        x_pre = functions.apply(self.pre_ffn_norms[unit_idx], x)
        y: Array = self.ffns[unit_idx](x_pre, route, functions=functions)
        y = functions.apply(self.post_ffn_norms[unit_idx], y)
        if self.layer_scale:
            xp = array_api_compat.array_namespace(x)
            device = x.device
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
        restore_module_variables(
            self,
            variables,
            self._CONV_MODULES + self._ATTENTION_MODULES,
            self._FFN_LISTS + self._ATTENTION_LISTS,
        )
        if self.adam_ffn_layer_scales is not None:
            restore_parameter_list(self, variables, "adam_ffn_layer_scales")

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.adam_ffn_layer_scales is not None:
            for scale in self.adam_ffn_layer_scales:
                yield scale, "adam"

    def _use_infer_activation_checkpoint(
        self, functions: DPA4Functions, *tensors: torch.Tensor
    ) -> bool:
        return (
            not self.training
            and functions.checkpoint
            and torch.is_grad_enabled()
            and any(tensor.requires_grad for tensor in tensors)
        )

    def _run_projected_so2(
        self,
        source: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> torch.Tensor:
        if self._use_infer_activation_checkpoint(functions, source, radial_feat):
            # The halo exchange precedes this call, so recomputing the
            # convolution never issues a second exchange in backward. The
            # packed Wigner runs are differentiable and shared across blocks
            # of one degree; populate them outside the checkpoint so the first
            # pass and its replay see the same cached tensors.
            if (conv := functions.layers.get(self.so2_conv)) is not None:
                conv.prepare_checkpoint_runs(self.so2_conv, edge_cache)
            cache = dataclasses.replace(
                edge_cache,
                D_to_m_cache=None,
                Dt_from_m_cache=None,
            )
            return _checkpoint(
                self._projected_so2, source, cache, radial_feat, functions
            )
        return self._projected_so2(source, edge_cache, radial_feat, functions=functions)

    def _run_ffn_unit(
        self,
        x: torch.Tensor,
        unit_idx: int,
        route: Any = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> torch.Tensor:
        run_ffn = self._ffn_unit
        if self._use_infer_activation_checkpoint(functions, x):
            return _checkpoint(run_ffn, x, unit_idx, route, functions)
        return run_ffn(x, unit_idx, route, functions)
