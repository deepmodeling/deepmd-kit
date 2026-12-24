# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed block-diagonal Wigner runs, the layout the rotation kernels read.

With ``mmax == 1`` the block-diagonal Wigner-D matrix of degree ``lmax`` keeps,
per degree ``l``, only the orders ``m in {0}`` (``l == 0``) or ``{0, -1, +1}``.
Both rotation directions contract a degree block against those three rows: the
rotate-to-local forms the three reduced rows from every input coefficient, and
the rotate-back re-expands every output coefficient from the same three rows,
because the local feature has no other non-zero rows. A degree block therefore
reduces to ``3 (2l + 1)`` numbers, and the three bands are laid out one after
another with one entry of slack each, which shifts them onto a single
``(E, NW)`` tensor of ``NW = 3 D - 2`` floats for ``D = (lmax + 1) ** 2``:

==============  ==========================  =============================
band            packed index                dense entry ``(row, col)``
==============  ==========================  =============================
``m = 0``       ``l^2 + j``                 ``(l^2 + l, l^2 + j)``
``m = -1``      ``D + l^2 - 1 + j``         ``(l^2 + l - 1, l^2 + j)``
``m = +1``      ``2 D + l^2 - 2 + j``       ``(l^2 + l + 1, l^2 + j)``
==============  ==========================  =============================

with ``0 <= j < 2 l + 1``. The entries are exactly the set
:func:`deepmd.pt_expt.kernels.cuda.dpa4.so2_conv._reduced_rows` enumerates and
``deepmd::dpa4_wigner_runs`` evaluates from the edge quaternions, so the packed
tensor replaces the dense ``(E, D, D)`` pair wherever the dense blocks are
skipped, and the two are the same data with every off-structural entry zero.

The dense blocks stay the interface of the array-API reference and of the
operators that read arbitrary Wigner entries (the dense rotation kernels, the
Wigner monomial evaluator and the zonal coupling gather of the general
initial embedding). The bridges below convert a packed run into those dense
blocks and a dense gradient back into the run's gradient, which is what the
eager fallbacks of the packed kernels use.

The rotation kernels address the packed operand through a small ``@triton.jit``
helper of the same name, ``rotation_entry_offset``, which maps an entry's dense
``(row, column)`` or its packed slot onto one index. Triton resolves a kernel's
global names from the module the kernel is defined in, and Inductor rebuilds
that module's namespace when it precompiles a kernel for a frozen archive, so a
helper imported from here is invisible at that point. Each module that launches
a rotation kernel therefore carries its own copy of the six-line helper, and the
copies must stay identical to the one in :mod:`.flash_atten`.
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


@cache
def _structural_offsets(lmax: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Flat dense positions of the packed entries, and of their transposes.

    Returns
    -------
    tuple of tuple of int
        ``(positions, transposed)`` with ``packed_width(lmax)`` entries each.
        ``positions[p]`` is ``row * D + col`` of the dense block-diagonal
        Wigner-D entry that packed slot ``p`` stores, and ``transposed[p]`` is
        ``col * D + row``, the position of the transpose ``Dt = D^T``.
    """
    lmax = int(lmax)
    dim = (lmax + 1) ** 2
    positions: list[int] = [0] * (3 * dim - 2)
    for degree in range(lmax + 1):
        base = degree * degree
        row = base + degree
        half = 2 * degree + 1
        for j in range(half):
            column = base + j
            positions[base + j] = row * dim + column
            if degree >= 1:
                positions[dim + base - 1 + j] = (row - 1) * dim + column
                positions[2 * dim + base - 2 + j] = (row + 1) * dim + column
    transposed = [(position % dim) * dim + position // dim for position in positions]
    return tuple(positions), tuple(transposed)


def structural_positions(lmax: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Flat dense positions of the packed entries as device tensors.

    Parameters
    ----------
    lmax : int
        Maximum spherical-harmonic degree.
    device : torch.device
        Device of the returned index tensors.

    Returns
    -------
    tuple of torch.Tensor
        ``(positions, transposed)`` with shape ``(3 D - 2,)``, int64.
    """
    positions, transposed = _structural_offsets(int(lmax))
    return (
        torch.tensor(positions, dtype=torch.int64, device=device),
        torch.tensor(transposed, dtype=torch.int64, device=device),
    )


def packed_to_dense(runs: Tensor, lmax: int) -> Tensor:
    """Dense block-diagonal blocks from a packed run.

    Parameters
    ----------
    runs : Tensor
        Packed runs with shape ``(E, 3 D - 2)``.
    lmax : int
        Maximum spherical-harmonic degree.

    Returns
    -------
    Tensor
        Dense blocks with shape ``(E, D, D)`` whose off-structural entries are
        exactly zero.
    """
    n_edge = runs.shape[0]
    dim = (int(lmax) + 1) ** 2
    positions, _ = structural_positions(int(lmax), runs.device)
    dense = runs.new_zeros((n_edge, dim * dim))
    dense.index_copy_(1, positions, runs)
    return dense.view(n_edge, dim, dim)


def packed_to_dense_transposed(runs: Tensor, lmax: int) -> Tensor:
    """Dense transposed blocks ``Dt = D^T`` from a packed run.

    Parameters
    ----------
    runs : Tensor
        Packed runs with shape ``(E, 3 D - 2)``.
    lmax : int
        Maximum spherical-harmonic degree.

    Returns
    -------
    Tensor
        Dense blocks with shape ``(E, D, D)`` whose off-structural entries are
        exactly zero.
    """
    n_edge = runs.shape[0]
    dim = (int(lmax) + 1) ** 2
    _, transposed = structural_positions(int(lmax), runs.device)
    dense = runs.new_zeros((n_edge, dim * dim))
    dense.index_copy_(1, transposed, runs)
    return dense.view(n_edge, dim, dim)


def dense_to_packed(dense: Tensor, lmax: int) -> Tensor:
    """Packed gradient of a run from the dense gradient of its blocks.

    Parameters
    ----------
    dense : Tensor
        Dense gradient with shape ``(E, D, D)`` of the block-diagonal
        Wigner-D entries.
    lmax : int
        Maximum spherical-harmonic degree.

    Returns
    -------
    Tensor
        Packed gradient with shape ``(E, 3 D - 2)``. Every off-structural
        entry of ``dense`` multiplies a constant zero of the packed operand and
        is discarded.
    """
    n_edge = dense.shape[0]
    positions, _ = structural_positions(int(lmax), dense.device)
    return dense.reshape(n_edge, -1).index_select(1, positions)


def dense_transposed_to_packed(dense_dt: Tensor, lmax: int) -> Tensor:
    """Packed gradient of a run from the dense gradient of its transposes.

    Parameters
    ----------
    dense_dt : Tensor
        Dense gradient with shape ``(E, D, D)`` of the transposed
        Wigner-D entries ``Dt = D^T``.
    lmax : int
        Maximum spherical-harmonic degree.

    Returns
    -------
    Tensor
        Packed gradient with shape ``(E, 3 D - 2)``.
    """
    n_edge = dense_dt.shape[0]
    _, transposed = structural_positions(int(lmax), dense_dt.device)
    return dense_dt.reshape(n_edge, -1).index_select(1, transposed)


__all__ = [
    "dense_to_packed",
    "dense_transposed_to_packed",
    "packed_to_dense",
    "packed_to_dense_transposed",
    "packed_width",
    "structural_positions",
]
