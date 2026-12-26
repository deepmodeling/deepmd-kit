# SPDX-License-Identifier: LGPL-3.0-or-later
"""pt_expt interaction block with eval-time activation checkpointing.

The dpmodel :class:`SeZMInteractionBlock` is array-API only and never
checkpoints (array-API has no ``torch.utils.checkpoint``).  This wrapper injects
the reference pt activation-checkpoint policy around the two recomputable units
of the block -- the SO(2) convolution and each FFN subblock -- mirroring
``deepmd.pt.model.descriptor.sezm_nn.block``.  Checkpointing trades compute for
memory on the eval-time autograd path (force from ``autograd.grad``) and is
opt-in through the ``DP_ACT_INFER`` environment variable.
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
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.utils.canonical_graph import (
    BorderPlan,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )

# Environment values that enable an inference flag.
_TRUTHY = {"1", "true", "yes", "on"}


def exchange_ghost_features(
    x: torch.Tensor,
    comm_dict: dict[str, torch.Tensor] | BorderPlan,
) -> torch.Tensor:
    """Refresh ghost-node rows from their owner ranks.

    Port of the pt-native SeZM exchange (``sezm_nn/block.py``): the node
    multipole tensor is flattened to ``(nall, D*1*C)`` rows and exchanged
    whole-row; SO(3) coefficients live in the shared global frame, so the
    owner-to-ghost copy is exact and equivariant. The border plan of a lower
    that carries the exchange in its main program, the compact canonical
    lower or the graph lower of a native-spin model, refreshes the rows on
    the device of the features; the tensors of the with-comm graph lower
    drive ``border_op`` with its host send lists. Both carry a registered
    backward for gradient reverse-communication.

    Parameters
    ----------
    x
        Extended node features with shape ``(nall, D, 1, C)`` in block
        precision. Owned rows lead; ghost rows are overwritten.
    comm_dict
        The border plan of a lower that carries the exchange in its main
        program, or the border-exchange tensors ``send_list``,
        ``send_proc``, ``recv_proc``, ``send_num``, ``recv_num``,
        ``communicator``, ``nlocal``, ``nghost``.

    Returns
    -------
    torch.Tensor
        ``x`` with ghost rows refreshed, same shape.

    Raises
    ------
    NotImplementedError
        When ``comm_dict`` carries ``has_spin`` — spin models do not route
        the DPA4 graph lower.
    """
    # Border operators exchange contiguous rows, including zero-row domains.
    rows = x.flatten(start_dim=1).contiguous()
    if isinstance(comm_dict, BorderPlan):
        return comm_dict.exchange(rows).reshape(x.shape)
    if "has_spin" in comm_dict:
        raise NotImplementedError("spin models do not route the DPA4 graph lower")
    exchanged = torch.ops.deepmd_export.border_op(
        comm_dict["send_list"],
        comm_dict["send_proc"],
        comm_dict["recv_proc"],
        comm_dict["send_num"],
        comm_dict["recv_num"],
        rows,
        comm_dict["communicator"],
        comm_dict["nlocal"],
        comm_dict["nghost"],
    )
    return exchanged.reshape(x.shape)


@torch_module
class SeZMInteractionBlock(SeZMInteractionBlockDP):
    """SeZM interaction block with eval-time activation checkpointing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._act_infer = (
            os.environ.get("DP_ACT_INFER", "").strip().lower() in _TRUTHY
            and os.environ.get("DP_COMPILE_INFER", "").strip().lower() not in _TRUTHY
        )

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
            if provider is not None and edge_cache.csr_cache is not None:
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
