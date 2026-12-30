# SPDX-License-Identifier: LGPL-3.0-or-later
"""Wigner-D calculator with an opt-in accelerated monomial fast path.

The dpmodel :class:`WignerDCalculator` is array-API only and evaluates the
degree ``l >= 2`` monomial design matrices through the dense power-table chain.
The accelerated path covers the shared ``l >= 3`` kernel and the
``l = 2`` degree-4 contraction.

The monomial operator is supplied by the selected Triton or cuTile inference
backend. It runs only during inference (``not self.training``) on CUDA; training
and CPU inference use the dpmodel dense path.
"""

from __future__ import (
    annotations,
)

from itertools import (
    product,
)

import numpy as np
import torch

from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
    WignerDCalculator as WignerDCalculatorDP,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.kernels.dispatch import (
    triton_infer_level,
    use_cutile_infer,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)


class WignerDCalculator(Module, WignerDCalculatorDP):
    """Wigner-D calculator with an opt-in accelerated monomial inference path."""

    def _set_small_order_kernels(self, kernels: dict[str, np.ndarray]) -> None:
        """Prepare fused monomials in host precision before device placement."""
        # Flatten the monomial exponent tables to Python constants in
        # eager context: the fused monomial operator bakes them into the
        # kernel at compile time, and a trace-time ``.tolist()`` would
        # create unbacked symbols under ``make_fx`` and abort export.
        self._monomial_exponents_flat: dict[str, list[int]] = {}
        for degree in range(3, min(self.lmax, 6) + 1):
            name = f"exp_l{degree}"
            self._monomial_exponents_flat[name] = kernels[name].reshape(-1).tolist()
        # The monomial basis routes through whichever accelerated backend
        # is selected; the two gates are mutually exclusive.
        self._use_cutile_monomials = use_cutile_infer()
        self._use_triton_monomials = triton_infer_level() >= 1
        # The l = 2 contraction tensor collapsed onto the 35 unique
        # degree-4 monomials: column m of the coefficient matrix sums
        # C_l2[:, :, p] over the 4^4 index tuples p whose component
        # multiplicities equal the monomial exponents.
        exp_l2: list[int] = []
        columns: list[np.ndarray] = []
        index_of: dict[tuple[int, int, int, int], int] = {}
        c_l2 = kernels["C_l2"]
        for p in product(range(4), repeat=4):
            counts = (p.count(0), p.count(1), p.count(2), p.count(3))
            if counts not in index_of:
                index_of[counts] = len(index_of)
                exp_l2.extend(counts)
                columns.append(np.zeros_like(c_l2[:, :, 0, 0, 0, 0]))
            columns[index_of[counts]] = (
                columns[index_of[counts]] + c_l2[:, :, p[0], p[1], p[2], p[3]]
            )
        self._monomial_exponents_flat["exp_l2"] = exp_l2
        set_buffer(
            self,
            "_l2_monomial_coeff",
            np.stack([c.reshape(-1) for c in columns], axis=0),
            persistent=False,
        )
        super()._set_small_order_kernels(kernels)

    def _kernel_on(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """Return a low-order kernel buffer on the device of ``like``.

        The buffers travel with the module, which is the right default. A CPU
        export of a CUDA-resident model is the exception: it traces with CPU
        inputs while the module stays on its device, and the mismatch surfaces
        as a fake-tensor device error deep inside the contraction. Reading them
        through here keeps that case a no-op copy on the tracing device.
        """
        kernel = getattr(self, name)
        return kernel if kernel.device == like.device else kernel.to(like.device)

    def _monomial_matrix(
        self,
        edge_quaternion: torch.Tensor,
        exp_name: str,
        max_power: int,
    ) -> torch.Tensor:
        """Evaluate one degree kernel's monomial basis, with the fused fast path.

        On the CUDA inference path the fused operator evaluates the monomials
        in registers with the exponent table baked in at compile time (see
        :mod:`.triton.wigner_monomials`); construction-time solves and CPU
        targets keep the dense power-table chain.
        """
        exponents = self._monomial_exponents_flat.get(exp_name)
        if (
            exponents is not None
            and edge_quaternion.is_cuda
            and not self.training
            and (self._use_triton_monomials or self._use_cutile_monomials)
            and supports_block_kernels(self.training)
        ):
            if self._use_cutile_monomials:
                from deepmd.execution.kernels.dpa4.gpu.nv.cutile.wigner_monomials import (
                    wigner_monomials as monomial_basis,
                )
            else:
                from deepmd.execution.kernels.dpa4.gpu.nv.triton.wigner_monomials import (
                    wigner_monomials as monomial_basis,
                )

            return monomial_basis(edge_quaternion, exponents, max_power)
        return super()._monomial_matrix(edge_quaternion, exp_name, max_power)

    def _compute_l2_block(self, edge_quaternion: torch.Tensor) -> torch.Tensor:
        """Compute the ``l=2`` block from the degree-4 quaternion contraction.

        The fused inference path collapses the 256 rank-4 index tuples onto
        the 35 unique degree-4 monomials, replacing the ``(E, 4, 4, 4, 4)``
        outer product with a monomial evaluation and one ``(E, 35) x (35, 25)``
        product with no large intermediate.
        """
        exponents = self._monomial_exponents_flat.get("exp_l2")
        if (
            exponents is not None
            and edge_quaternion.is_cuda
            and not self.training
            and (self._use_triton_monomials or self._use_cutile_monomials)
            and supports_block_kernels(self.training)
        ):
            if self._use_cutile_monomials:
                from deepmd.execution.kernels.dpa4.gpu.nv.cutile.wigner_monomials import (
                    wigner_monomials as monomial_basis,
                )
            else:
                from deepmd.execution.kernels.dpa4.gpu.nv.triton.wigner_monomials import (
                    wigner_monomials as monomial_basis,
                )

            monomials = monomial_basis(edge_quaternion, exponents, 4)
            # The dpmodel-derived coefficient stays fp64, so it follows the
            # base calculator's runtime cast to the edge compute dtype.
            coeff = self._kernel_on("_l2_monomial_coeff", monomials)
            D_flat = torch.matmul(monomials, coeff.to(monomials.dtype))
            return D_flat.view(edge_quaternion.shape[0], 5, 5)
        return super()._compute_l2_block(edge_quaternion)
