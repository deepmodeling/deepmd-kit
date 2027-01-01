# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed Wigner rows and their coordinate derivative for CUDA inference."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.kernels.device.nv.dpa4.cuda.availability import (
    supports_inference,
)
from deepmd.execution.kernels.dpa4.wigner_tables import (
    cached_wigner_runs,
    wigner_run_tables,
)
from deepmd.execution.kernels.matching.registration import (
    bind_operator,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )


def op_available() -> bool:
    """Check the CUDA implementation and its coordinate pullback."""
    return supports_inference("dpa4_wigner_runs")


def _runs_fake(
    quat: torch.Tensor,
    mono_coeff: torch.Tensor,
    mono_exp: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    del mono_exp, lmax
    return quat.new_empty(quat.shape[0], mono_coeff.shape[0])


def _runs_backward_fake(
    grad_runs: torch.Tensor,
    quat: torch.Tensor,
    dmono_coeff: torch.Tensor,
    dmono_exp: torch.Tensor,
) -> torch.Tensor:
    del grad_runs, dmono_coeff, dmono_exp
    return torch.empty_like(quat)


def _runs_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del output
    quat, mono_coeff, mono_exp, lmax = inputs
    del mono_coeff, mono_exp
    ctx.lmax = int(lmax)
    ctx.save_for_backward(quat)
    ctx.set_materialize_grads(False)


def _runs_backward(ctx: Any, grad_runs: torch.Tensor) -> tuple:
    (quat,) = ctx.saved_tensors
    dmono_coeff, dmono_exp = wigner_run_tables(ctx.lmax, derivative=True).on(
        quat.device
    )
    g_quat = torch.ops.deepmd.dpa4_wigner_runs_backward(
        grad_runs.contiguous(),
        quat,
        dmono_coeff,
        dmono_exp,
    )
    return g_quat, None, None, None


bind_operator(
    "dpa4_wigner_runs",
    _runs_fake,
    backward=_runs_backward,
    setup_context=_runs_setup_context,
)
bind_operator("dpa4_wigner_runs_backward", _runs_backward_fake)


class WignerRuns:
    """Packed Wigner rows read by both rotation directions and the embedding.

    Each edge stores the structural nonzeros of orders 0, -1 and +1 in
    ``3 D - 2`` entries, where ``D = (lmax + 1) ** 2``. The first D entries
    hold the zonal rows. A shared build accumulates cotangents from all
    consumers before differentiating with respect to the edge quaternions.
    """

    def __init__(self, lmax: int) -> None:
        self.lmax = int(lmax)
        self._tables = wigner_run_tables(self.lmax)

    def _build(self, quat: torch.Tensor) -> torch.Tensor:
        coeff, exp = self._tables.on(quat.device)
        return torch.ops.deepmd.dpa4_wigner_runs(
            quat.contiguous(), coeff, exp, self.lmax
        )

    def edge_runs(self, edge_cache: EdgeCache) -> torch.Tensor:
        """Return packed rows with shape (E, 3 D - 2) for this geometry."""
        return cached_wigner_runs(edge_cache, self.lmax, self._build)
