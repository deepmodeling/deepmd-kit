# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    NamedTuple,
    Self,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.tensors.array_api import (
    Array,
    xp_take_rows,
)


class TypeEmbedding(NamedTuple):
    """Learned element features with explicit row identities.

    The rows of ``values`` follow ``type_map``, including any virtual sites.
    A separate final padding row has no type name. The optional ``prior``
    contains the fixed input features before their learned transformation,
    in type order without padding.
    """

    values: Array
    type_map: tuple[str, ...]
    virtual_rows: tuple[int, ...] = ()
    padding_row: int | None = None
    prior: Array | None = None

    def select(self, rows: Array, type_map: tuple[str, ...]) -> Self:
        """Gather the rows used by a composition and retain a distinct padding row."""
        values = xp_take_rows(self.values, rows)
        if self.padding_row is not None:
            xp = array_api_compat.array_namespace(values)
            values = xp.concat((values, self.values[self.padding_row :]), axis=0)
        return type(self)(
            values,
            type_map,
            padding_row=None if self.padding_row is None else len(type_map),
            prior=None if self.prior is None else xp_take_rows(self.prior, rows),
        )


class GraphFeatures(NamedTuple):
    """Node features on a common graph axis before vacuum subtraction.

    The optional Cartesian vectors have shape (N, 3, C1). The rotation
    matrix belongs to the fitting and is independent of the vector channels.
    The optional site energy has shape (N, 1) and excludes any separate
    on-site spin energy supplied by ``onsite_spin_energy``. A hybrid sums
    each contribution separately. The atomic model adds both terms to
    the fitted energy, subtracting each term's isolated-atom value when
    a vacuum reference is active.
    """

    invariant: Array
    rot_mat: Array | None = None
    site_energy: Array | None = None
    l1: Array | None = None

    @classmethod
    def for_fitting(
        cls, invariant: Array, rot_mat: Array | None = None
    ) -> "GraphFeatures":
        """Return features in the interface precision after descriptor evaluation."""
        xp = array_api_compat.array_namespace(invariant)
        dtype = get_xp_precision(xp, "global")
        return cls(
            xp.astype(invariant, dtype, copy=False),
            xp.astype(rot_mat, dtype, copy=False) if rot_mat is not None else None,
        )
