# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 interaction block with eval-time activation checkpointing.

The SO(2) convolution and each FFN subblock can be recomputed during
differentiation. Activation checkpointing trades computation for
memory on the eval-time autograd path (force from ``autograd.grad``) and is
controlled by ``DP_ACT_INFER`` in eager mode. The exporter selects the
schedule independently for each compiled program.
"""

from __future__ import (
    annotations,
)

import dataclasses
import os
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch.utils.checkpoint import (
    checkpoint,
)

from deepmd.dpmodel.descriptor.dpa4_nn.block import (
    SeZMInteractionBlock as SeZMInteractionBlockDP,
)
from deepmd.dpmodel.descriptor.dpa4_nn.utils import (
    kernels_enabled,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.geometry.communication import (
    exchange_graph_rows,
)

from .attn_res import (
    DepthAttnRes,
)
from .ffn import (
    EquivariantFFN,
)
from .norm import (
    EquivariantRMSNorm,
)
from .so2 import (
    SO2Convolution,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        BorderPlan,
    )

# Environment values that enable an inference flag.
_TRUTHY = {"1", "true", "yes", "on"}


def exchange_ghost_features(
    x: torch.Tensor,
    comm_dict: dict[str, torch.Tensor] | BorderPlan,
) -> torch.Tensor:
    """Exchange the multipole coefficients of each node as a single row.

    The input and result have shape (N, D, 1, C). A translation leaves the
    coefficients unchanged because all ranks use the same Cartesian frame.
    """
    rows = x.flatten(start_dim=1)
    return exchange_graph_rows(rows, comm_dict).reshape(x.shape)


class SeZMInteractionBlock(Module, SeZMInteractionBlockDP):
    """SeZM interaction block with eval-time activation checkpointing."""

    _equivariant_norm_cls = EquivariantRMSNorm
    _convolution_cls = SO2Convolution
    _ffn_cls = EquivariantFFN
    _depth_attention_cls = DepthAttnRes

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._act_infer = (
            os.environ.get("DP_ACT_INFER", "").strip().lower() in _TRUTHY
            and os.environ.get("DP_COMPILE_INFER", "").strip().lower() not in _TRUTHY
        )

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.adam_ffn_layer_scales is not None:
            for scale in self.adam_ffn_layer_scales:
                yield scale, "adam"

    def set_export_checkpointing(self, enabled: bool) -> None:
        """Select local activation recomputation on the exporter's private model."""
        self._act_infer = enabled

    def _use_infer_activation_checkpoint(self, *tensors: torch.Tensor) -> bool:
        return (
            not self.training
            and self._act_infer
            and torch.is_grad_enabled()
            and any(tensor.requires_grad for tensor in tensors)
        )

    def _exchange_features(
        self, x: torch.Tensor, comm_dict: dict[str, torch.Tensor] | BorderPlan
    ) -> torch.Tensor:
        return exchange_ghost_features(x, comm_dict)

    def _run_projected_so2(
        self,
        source: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
    ) -> torch.Tensor:
        if self._use_infer_activation_checkpoint(source, radial_feat):
            # The halo exchange precedes this call, so recomputing the
            # convolution never issues a second exchange in backward. The
            # packed Wigner runs are differentiable and shared across blocks
            # of one degree; populate them outside the checkpoint so the first
            # pass and its replay see the same cached tensors.
            provider = self.so2_conv._cuda_conv_fn
            if provider is None and edge_cache.D_full is None:
                provider = self.so2_conv._inference_runs
            if (
                provider is not None
                and edge_cache.csr_cache is not None
                and kernels_enabled(self.so2_conv)
            ):
                provider.edge_runs(edge_cache)
            cache = dataclasses.replace(
                edge_cache,
                D_to_m_cache=None,
                Dt_from_m_cache=None,
            )
            return checkpoint(
                super()._run_projected_so2,
                source,
                cache,
                radial_feat,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        return super()._run_projected_so2(source, edge_cache, radial_feat)

    def _run_ffn_unit(
        self,
        x: torch.Tensor,
        unit_idx: int,
        route: Any = None,
    ) -> torch.Tensor:
        if self._use_infer_activation_checkpoint(x):
            return checkpoint(
                lambda x_: self._run_ffn_unit_impl(x_, unit_idx, route),
                x,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        return self._run_ffn_unit_impl(x, unit_idx, route)
