# SPDX-License-Identifier: LGPL-3.0-or-later
"""Coefficient layout of the reduced SO(2) basis as the cuTile kernels see it.

The canonical reduced layout is defined once, in
:mod:`deepmd.dpmodel.descriptor.dpa4.equivariant.layout`, and is reused here rather
than restated. This module adds the two things the tile programming model needs
on top of it: the structural non-zeros of the reduced rotation, which fix the
coefficient numbering every generated kernel shares, and the power-of-two padded
extents, which every tile must have.

Three layouts appear throughout the package and the kernels must agree on them
exactly:

full basis
    ``(lmax + 1)^2`` spherical-harmonic coefficients ordered by ``(l, m)``, the
    layout of the node features and of the per-edge Wigner-D blocks.
reduced m-major
    ``3 * lmax + 1`` rows at ``mmax == 1``: the ``m = 0`` degrees first, then
    ``m = -1``, then ``m = +1``. The mixing stack operates here, and the layout
    is block diagonal over ``|m|``.
padded groups
    each ``|m|`` group widened to a power-of-two degree count. Padded degrees
    carry exact zeros in both the activation and the weight, so a padded
    contraction equals the exact one.
"""

from __future__ import (
    annotations,
)

import dataclasses

from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    compact_degree_kernel_size,
    get_so3_dim_of_lmax,
)
from deepmd.execution.kernels.device.nv.dpa4.cutile.codegen import (
    next_pow2,
)
from deepmd.execution.kernels.dpa4.wigner_tables import (
    wigner_entries,
)

__all__ = ["Rotation", "SO2TileLayout"]


class Rotation:
    """Index structural Wigner entries for the two contraction directions.

    Each packed slot holds the reduced row, dense row and dense column as
    Python integers. The scalar-order row of every degree covers all dense
    columns, including degree zero.
    """

    def __init__(self, lmax: int, mmax: int = 1) -> None:
        self.entries = tuple(wigner_entries(lmax, mmax))
        self.by_row: dict[int, list[tuple[int, int]]] = {}
        self.by_full: dict[int, list[tuple[int, int]]] = {}
        for slot, (reduced, _, column) in enumerate(self.entries):
            self.by_row.setdefault(reduced, []).append((slot, column))
            self.by_full.setdefault(column, []).append((slot, reduced))


@dataclasses.dataclass(frozen=True)
class SO2TileLayout:
    """Every extent the generated kernels of one block layout need.

    Attributes
    ----------
    lmax, focus_dim
        Configuration of the convolution block.
    """

    lmax: int
    focus_dim: int

    @property
    def key(self) -> tuple[int, int]:
        """Shape key for the launch-configuration tables."""
        return (self.lmax, self.focus_dim)

    @property
    def n_m0(self) -> int:
        """Real degree count of the ``m = 0`` group."""
        return self.lmax + 1

    @property
    def n_m1(self) -> int:
        """Real degree count of the ``|m| = 1`` group."""
        return 2 * self.lmax

    @property
    def pad_m0(self) -> int:
        """``m = 0`` degree count rounded up to a power of two."""
        return next_pow2(self.n_m0)

    @property
    def pad_m1(self) -> int:
        """``|m| = 1`` degree count rounded up to a power of two."""
        return next_pow2(self.n_m1)

    @property
    def width_m0(self) -> int:
        """Padded ``m = 0`` group width in channels, a tile extent of the stack."""
        return self.pad_m0 * self.focus_dim

    @property
    def width_m1(self) -> int:
        """Padded ``|m| = 1`` group width in channels, a tile extent of the stack."""
        return self.pad_m1 * self.focus_dim

    @property
    def dim(self) -> int:
        """Full-basis coefficient count."""
        return get_so3_dim_of_lmax(self.lmax)

    @property
    def row(self) -> int:
        """Reduced-layout width in channels, the stride of the activation."""
        return (3 * self.lmax + 1) * self.focus_dim

    @property
    def kernel_size(self) -> int:
        """Compact per-edge degree-mixing kernel size at rank one."""
        return compact_degree_kernel_size(self.lmax, 1)
