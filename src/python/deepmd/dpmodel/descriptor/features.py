# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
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
