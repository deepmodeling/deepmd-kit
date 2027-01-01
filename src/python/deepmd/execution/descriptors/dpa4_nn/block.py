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
from contextvars import (
    copy_context,
)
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
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.runtime.communication import (
    exchange_graph_rows,
)
from deepmd.execution.runtime.policy import (
    infer_activation_checkpointing,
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
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.execution.runtime.communication import (
        RowExchange,
    )


def _checkpoint(operation: Callable[..., torch.Tensor], *inputs: Any) -> torch.Tensor:
    """Recompute under the forward call's device and derivative policies."""
    context = copy_context()

    def run(*args: Any) -> torch.Tensor:
        # The caller may differentiate after leaving the evaluation scope.
        # A fresh context permits independent pullbacks on a retained graph.
        return context.copy().run(operation, *args)

    return checkpoint(run, *inputs, use_reentrant=False, preserve_rng_state=True)


class SeZMInteractionBlock(Module, SeZMInteractionBlockDP):
    """SeZM interaction block with eval-time activation checkpointing."""

    _equivariant_norm_cls = EquivariantRMSNorm
    _convolution_cls = SO2Convolution
    _ffn_cls = EquivariantFFN
    _depth_attention_cls = DepthAttnRes

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._act_infer = infer_activation_checkpointing()

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.adam_ffn_layer_scales is not None:
            for scale in self.adam_ffn_layer_scales:
                yield scale, "adam"

    def set_activation_checkpointing(self, enabled: bool) -> None:
        """Choose whether the block recomputes activations during differentiation."""
        self._act_infer = enabled

    def _use_infer_activation_checkpoint(self, *tensors: torch.Tensor) -> bool:
        return (
            not self.training
            and self._act_infer
            and torch.is_grad_enabled()
            and any(tensor.requires_grad for tensor in tensors)
        )

    def _exchange_features(
        self, x: torch.Tensor, comm_dict: dict[str, torch.Tensor] | RowExchange
    ) -> torch.Tensor:
        """Exchange each node's multipole coefficients as a single row.

        All ranks use the same Cartesian frame. The adjoint accumulates
        the ghost coefficients' gradients on their owners.
        """
        rows = x.flatten(start_dim=1)
        return exchange_graph_rows(rows, comm_dict).reshape(x.shape)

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
            self.so2_conv.prepare_checkpoint_runs(edge_cache)
            cache = dataclasses.replace(
                edge_cache,
                D_to_m_cache=None,
                Dt_from_m_cache=None,
            )
            return _checkpoint(super()._run_projected_so2, source, cache, radial_feat)
        return super()._run_projected_so2(source, edge_cache, radial_feat)

    def _run_ffn_unit(
        self,
        x: torch.Tensor,
        unit_idx: int,
        route: Any = None,
    ) -> torch.Tensor:
        run_ffn = super()._run_ffn_unit
        if self._use_infer_activation_checkpoint(x):
            return _checkpoint(run_ffn, x, unit_idx, route)
        return run_ffn(x, unit_idx, route)
