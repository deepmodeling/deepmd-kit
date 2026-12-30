# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed block-diagonal Wigner runs, the layout the rotation kernels read.

With ``mmax == 1`` the block-diagonal Wigner-D matrix of degree ``lmax`` keeps,
per degree ``l``, only the orders ``m in {0}`` (``l == 0``) or ``{0, -1, +1}``.
Both directions use the same rows of each degree block. The scalar block
has one entry. Higher degrees have three rows of width 2l + 1. Omitting
the absent degree-zero entries from the two signed bands gives packed
width 3 D - 2, where D = (lmax + 1) ** 2.

==============  ==========================  =============================
band            packed index                dense entry ``(row, col)``
==============  ==========================  =============================
``m = 0``       ``l^2 + j``                 ``(l^2 + l, l^2 + j)``
``m = -1``      ``D + l^2 - 1 + j``         ``(l^2 + l - 1, l^2 + j)``
``m = +1``      ``2 D + l^2 - 2 + j``       ``(l^2 + l + 1, l^2 + j)``
==============  ==========================  =============================

with ``0 <= j < 2 l + 1``. The entries are exactly the set
:func:`deepmd.execution.kernels.dpa4.wigner_tables.wigner_entries` enumerates and
``deepmd::dpa4_wigner_runs`` evaluates from the edge quaternions, so the packed
tensor replaces the dense ``(E, D, D)`` pair wherever the dense blocks are
skipped, and the two are the same data with every off-structural entry zero.

The dense blocks stay the interface of the array-API reference and of the
operators that read arbitrary Wigner entries (the dense rotation kernels, the
Wigner monomial evaluator and the zonal coupling gather of the general
initial embedding). The bridges below convert a packed run into those dense
blocks and a dense gradient back into the run's gradient, which is what the
eager fallbacks of the packed kernels use.

Each kernel module defines its own _rotation_entry_offset so Inductor
can resolve it during archive precompilation. The two directions differ
in their dense addressing and share the packed order shown above.
"""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)

import torch
from torch import (
    Tensor,
)

from deepmd.execution.kernels.dpa4.wigner_tables import (
    wigner_entries,
)


def packed_width(lmax: int) -> int:
    """Number of packed entries of one edge, ``3 D - 2``.

    Parameters
    ----------
    lmax : int
        Maximum spherical-harmonic degree.

    Returns
    -------
    int
        Width of the packed run.
    """
    dim = (int(lmax) + 1) ** 2
    return 3 * dim - 2


def wigner_strides(wigner: Tensor) -> tuple[bool, int, int, int]:
    """Storage mode and addressing strides of a Wigner operand.

    A dense block-diagonal matrix has rank three and is addressed by its edge,
    row and column strides. A packed run has rank two and one contiguous slot
    per structural entry, so its row stride is zero and the kernels reach every
    entry through the packed index alone.

    Parameters
    ----------
    wigner : Tensor
        Dense blocks with shape ``(E, D, D)`` or packed runs with shape
        ``(E, 3 D - 2)``.

    Returns
    -------
    tuple
        ``(packed, edge_stride, row_stride, column_stride)``.

    Raises
    ------
    ValueError
        If ``wigner`` carries neither layout.
    """
    if wigner.dim() == 2:
        return True, wigner.stride(0), 0, wigner.stride(1)
    if wigner.dim() == 3:
        return False, wigner.stride(0), wigner.stride(1), wigner.stride(2)
    raise ValueError(
        f"wigner must have shape (E, D, D) or (E, 3 * D - 2), got rank {wigner.dim()}"
    )


@cache
def _structural_offsets(lmax: int, transposed: bool) -> tuple[int, ...]:
    """Flat dense offsets in the packed kernel order."""
    dim = (lmax + 1) ** 2
    return tuple(
        col * dim + row if transposed else row * dim + col
        for _, row, col in wigner_entries(lmax)
    )


def structural_positions(
    lmax: int, device: torch.device, *, transposed: bool = False
) -> Tensor:
    """Build the index of the selected dense layout with shape (3 * D - 2,)."""
    return torch.tensor(
        _structural_offsets(int(lmax), transposed), dtype=torch.int64, device=device
    )


def packed_to_dense(runs: Tensor, lmax: int, *, transposed: bool = False) -> Tensor:
    """Expand (E, 3 * D - 2) runs into contiguous (E, D, D) blocks of D or D transpose."""
    n_edge = runs.shape[0]
    dim = (int(lmax) + 1) ** 2
    positions = structural_positions(lmax, runs.device, transposed=transposed)
    dense = runs.new_zeros((n_edge, dim * dim))
    dense.index_copy_(1, positions, runs)
    return dense.view(n_edge, dim, dim)


def dense_to_packed(dense: Tensor, lmax: int, *, transposed: bool = False) -> Tensor:
    """Select the structural entries of a dense Wigner matrix or its transpose."""
    positions = structural_positions(lmax, dense.device, transposed=transposed)
    return dense.flatten(1).index_select(1, positions)
