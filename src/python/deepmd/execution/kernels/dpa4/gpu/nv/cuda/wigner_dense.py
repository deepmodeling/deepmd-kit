# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bindings for the fused DPA4 / SeZM dense Wigner-D build.

The CUDA operator ``deepmd::dpa4_wigner_dense`` (see
``cpp/ops/torch/dpa4/gpu/nv/wigner_dense.cu``) turns edge quaternions into the packed
block-diagonal pair ``(D_full, Dt_full)`` in one kernel. Every element of the
packed matrix is a homogeneous polynomial of degree ``2 l`` in the unit
quaternion; the tables built here fit those polynomials once per degree
against the reference calculator and store them as one sparse element-major
list, which the kernel evaluates in registers against a per-edge power table.

The kernel builds both outputs of shape (E, D, D) without materializing
the monomial basis or an intermediate block matrix.

The polynomial is differentiated as written. Its radial gradient component
(the homogeneity direction) is projected out upstream by the quaternion
normalization, so the extension ambiguity off the unit sphere does not reach
the geometry, matching the run-table operator of the fused convolution.
"""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.execution.kernels.dispatch import (
    bind_operator,
)
from deepmd.execution.kernels.dpa4.gpu.nv import (
    supports_inference,
)
from deepmd.execution.kernels.dpa4.wigner_tables import (
    WignerTables,
    monomial_exponents,
    monomials,
    wigner_samples,
)

__all__ = [
    "WignerDenseCuda",
    "make_cuda_wigner_dense",
    "op_available",
    "wigner_dense_tables",
]

_DENSE_TABLE_CACHE: dict[int, WignerTables] = {}

# Degrees above ten leave the dedicated monomial path of the reference
# calculator as well, so the fit target would change; the gate declines them.
_MAX_LMAX = 10

# Discard fitted coefficients below the structural-zero threshold before
# packing the polynomial in float32.
_PRUNE_TOL = 1e-9


def op_available() -> bool:
    """Check the CUDA implementation and its coordinate pullback."""
    return supports_inference("dpa4_wigner_dense")


def wigner_dense_tables(lmax: int) -> WignerTables:
    """
    Sparse element-major polynomial tables of the packed Wigner pair.

    Every block-diagonal element ``(l, r, c)`` is fitted on its own degree
    ``2 l`` monomial basis and pruned to its structural nonzeros.

    Parameters
    ----------
    lmax : int
        Maximum spherical-harmonic degree of the packed matrix.

    Returns
    -------
    WignerTables
        ``(elem_ptr, elem_pos, entry_coeff, entry_mono)`` on the CPU with
        shapes (NB + 1,) int32, (NB,) int32, (K,) fp32 and (K,) int32, where
        ``NB = sum_l (2 l + 1)^2`` counts the block-diagonal elements,
        ``elem_pos`` packs the dense position ``r * D + c`` and
        ``entry_mono`` packs the four exponents into one byte each.
    """
    cached = _DENSE_TABLE_CACHE.get(lmax)
    if cached is not None:
        return cached
    q, d_full = wigner_samples(lmax, monomial_exponents(2 * lmax).shape[0])
    n_fit = q.shape[0]
    dim = (lmax + 1) ** 2
    elem_ptr = [0]
    elem_pos: list[int] = []
    coeffs: list[float] = []
    monos: list[int] = []
    for l in range(lmax + 1):
        start = l * l
        size = 2 * l + 1
        block = d_full[:, start : start + size, start : start + size]
        exps = monomial_exponents(2 * l).to(q.device)
        sol = torch.linalg.lstsq(
            monomials(q, exps), block.reshape(n_fit, -1)
        ).solution.cpu()  # (M_2l, size * size)
        exps = exps.cpu()
        for r in range(size):
            for c in range(size):
                column = sol[:, r * size + c]
                for m in torch.nonzero(column.abs() > _PRUNE_TOL).flatten().tolist():
                    a, b, cc, d = (int(v) for v in exps[m])
                    coeffs.append(float(column[m]))
                    monos.append(a | (b << 8) | (cc << 16) | (d << 24))
                elem_pos.append((start + r) * dim + (start + c))
                elem_ptr.append(len(coeffs))

    tables = WignerTables(
        torch.tensor(elem_ptr, dtype=torch.int32, device="cpu"),
        torch.tensor(elem_pos, dtype=torch.int32, device="cpu"),
        torch.tensor(coeffs, dtype=torch.float32, device="cpu"),
        torch.tensor(monos, dtype=torch.int32, device="cpu"),
    )
    if tables.cacheable:
        _DENSE_TABLE_CACHE[lmax] = tables
    return tables


def _forward_fake(
    quat: torch.Tensor,
    elem_ptr: torch.Tensor,
    elem_pos: torch.Tensor,
    entry_coeff: torch.Tensor,
    entry_mono: torch.Tensor,
    lmax: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del elem_ptr, elem_pos, entry_coeff, entry_mono
    dim = (lmax + 1) ** 2
    n_edge = quat.shape[0]
    return (
        quat.new_empty((n_edge, dim, dim)),
        quat.new_empty((n_edge, dim, dim)),
    )


def _backward_fake(
    g_d: torch.Tensor,
    g_dt: torch.Tensor,
    quat: torch.Tensor,
    elem_ptr: torch.Tensor,
    elem_pos: torch.Tensor,
    entry_coeff: torch.Tensor,
    entry_mono: torch.Tensor,
    lmax: int,
) -> torch.Tensor:
    del g_d, g_dt, elem_ptr, elem_pos, entry_coeff, entry_mono, lmax
    return quat.new_empty(quat.shape)


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del output
    quat, elem_ptr, elem_pos, entry_coeff, entry_mono = inputs[:5]
    ctx.save_for_backward(quat, elem_ptr, elem_pos, entry_coeff, entry_mono)
    ctx.lmax = inputs[5]


def _backward(ctx: Any, g_d: torch.Tensor, g_dt: torch.Tensor) -> tuple:
    quat, elem_ptr, elem_pos, entry_coeff, entry_mono = ctx.saved_tensors
    g_quat = torch.ops.deepmd.dpa4_wigner_dense_backward(
        g_d.contiguous(),
        g_dt.contiguous(),
        quat,
        elem_ptr,
        elem_pos,
        entry_coeff,
        entry_mono,
        ctx.lmax,
    )
    return g_quat, None, None, None, None, None


bind_operator(
    "dpa4_wigner_dense",
    _forward_fake,
    backward=_backward,
    setup_context=_setup_context,
)
bind_operator("dpa4_wigner_dense_backward", _backward_fake)


class WignerDenseCuda:
    """Model entry matching the ``WignerCalculatorFn`` contract.

    The polynomial fit runs at construction, which is always an eager
    context; the call path only migrates the finished tables, so tracing the
    model never re-enters the fit.
    """

    def __init__(self, lmax: int) -> None:
        self.lmax = int(lmax)
        self._tables = wigner_dense_tables(self.lmax)

    def __call__(self, quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build the packed block-diagonal Wigner pair from unit quaternions.

        Parameters
        ----------
        quat : torch.Tensor
            Unit quaternions with shape (E, 4) in ``(w, x, y, z)`` order.

        Returns
        -------
        tuple of torch.Tensor
            ``(D_full, Dt_full)`` with shape (E, (lmax + 1)^2, (lmax + 1)^2),
            matching the reference calculator.
        """
        elem_ptr, elem_pos, entry_coeff, entry_mono = self._tables.on(quat.device)
        return torch.ops.deepmd.dpa4_wigner_dense(
            quat, elem_ptr, elem_pos, entry_coeff, entry_mono, self.lmax
        )


def make_cuda_wigner_dense(lmax: int, dtype: torch.dtype) -> WignerDenseCuda | None:
    """Bind the fused dense Wigner build for one degree, or decline.

    Returns
    -------
    WignerDenseCuda or None
        ``None`` when the operator is absent, the compute dtype is not
        float32, or the degree is outside the fitted monomial range.
    """
    if not op_available():
        return None
    if dtype != torch.float32:
        return None
    if not 1 <= int(lmax) <= _MAX_LMAX:
        return None
    return WignerDenseCuda(lmax)
