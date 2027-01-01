# SPDX-License-Identifier: LGPL-3.0-or-later
"""Wigner-D monomial evaluation for PyTorch.

CUDA inference can evaluate monomials for degrees two through six with
Triton or cuTile. Training, CPU inference and higher degrees use the
portable calculator.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
    WignerDCalculator as WignerDCalculatorDP,
)
from deepmd.execution.kernels.dispatch import (
    triton_infer_level,
    use_cutile_infer,
)
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)

if TYPE_CHECKING:
    import numpy as np


class WignerDCalculator(Module, WignerDCalculatorDP):
    """Wigner-D calculator with an opt-in accelerated monomial inference path."""

    _export_cuda: bool | None = None

    def set_export_device(self, device: torch.device) -> None:
        """Select the deployment device when tracing with CPU tensors."""
        self._export_cuda = is_nvidia(device)

    def _set_small_order_kernels(self, kernels: dict[str, np.ndarray]) -> None:
        """Prepare fused monomials in host precision before device placement."""
        # Flatten the monomial exponent tables to Python constants in
        # eager context: the fused monomial operator bakes them into the
        # kernel at compile time, and a trace-time ``.tolist()`` would
        # create unbacked symbols under ``make_fx`` and abort export.
        self._monomial_exponents_flat = {
            "exp_l2": kernels["exp_l2"].reshape(-1).tolist()
        }
        for group in self._groups:
            if group.degrees[-1] <= 6:
                name = group.exponent_name
                self._monomial_exponents_flat[name] = kernels[name].reshape(-1).tolist()
        self._use_cutile_monomials = use_cutile_infer()
        self._use_triton_monomials = triton_infer_level() >= 1
        set_buffer(
            self, "_l2_monomial_coeff", kernels["C_l2_monomial"], persistent=False
        )
        super()._set_small_order_kernels(kernels)

    def _accelerated_monomials(
        self,
        edge_quaternion: torch.Tensor,
        exp_name: str,
        max_power: int,
    ) -> torch.Tensor | None:
        """Evaluate a supported inference basis on the selected CUDA backend."""
        exponents = self._monomial_exponents_flat.get(exp_name)
        target_cuda = (
            edge_quaternion.is_cuda if self._export_cuda is None else self._export_cuda
        )
        # cuTile supports eager evaluation only; Triton follows the export target.
        use_cutile = (
            self._use_cutile_monomials
            and self._export_cuda is None
            and edge_quaternion.is_cuda
        )
        use_triton = self._use_triton_monomials and target_cuda
        if (
            exponents is not None
            and not self.training
            and (use_triton or use_cutile)
            and supports_block_kernels(self.training)
        ):
            if use_cutile:
                from deepmd.execution.kernels.dpa4.gpu.nv.cutile.wigner_monomials import (
                    wigner_monomials as monomial_basis,
                )
            else:
                from deepmd.execution.kernels.dpa4.gpu.nv.triton.wigner_monomials import (
                    wigner_monomials as monomial_basis,
                )

            return monomial_basis(edge_quaternion, exponents, max_power)
        return None

    def _monomial_matrix(
        self,
        edge_quaternion: torch.Tensor,
        exp_name: str,
        max_power: int,
    ) -> torch.Tensor:
        monomials = self._accelerated_monomials(edge_quaternion, exp_name, max_power)
        if monomials is not None:
            return monomials
        return super()._monomial_matrix(edge_quaternion, exp_name, max_power)

    def _compute_l2_block(
        self, edge_quaternion: torch.Tensor, *, zonal: bool
    ) -> torch.Tensor:
        """Project the 35 degree-four monomials or contract the dense tensor."""
        monomials = self._accelerated_monomials(edge_quaternion, "exp_l2", 4)
        if monomials is None:
            return super()._compute_l2_block(edge_quaternion, zonal=zonal)
        coeff = self._l2_monomial_coeff.to(monomials)
        if zonal:
            return torch.matmul(monomials, coeff[:, 10:15])
        flat = torch.matmul(monomials, coeff)
        return flat.view(edge_quaternion.shape[0], 5, 5)
