# SPDX-License-Identifier: LGPL-3.0-or-later
"""External image coordinates and candidate rows for bounded neighborhoods."""

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


class NeighborList:
    """Strategy that builds the extended neighbor environment from local atoms.

    Implementations may retain candidate pairs and search storage across
    calls. Each build evaluates the current coordinates at the cutoff and
    mixed limit supplied by the model.
    """

    def build(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        rcut: float,
        sel: list[int],
        *,
        pair_excl: "PairExcludeMask | None" = None,
    ) -> tuple[Array, Array, Array, Array]:
        """Build the extended system and a candidate neighbor list.

        Parameters
        ----------
        coord
            Local coordinates with shape (nf, nloc, 3) or (nf, 3 * nloc).
        atype
            Local atom types with shape (nf, nloc).
        box
            Cells with shape (nf, 3, 3) or (nf, 9). Omit for nonperiodic frames.
        rcut
            Cutoff radius in Å.
        sel
            The sum of sel sets the mixed neighbor limit. The model applies
            per-type quotas to the selected row. The model ranks oversized
            rows after provider exclusions, then truncates by distance.
        pair_excl : PairExcludeMask or None, optional
            When provided, excluded type pairs are erased from the returned
            neighbor list (entries set to ``-1``) by calling
            :func:`~deepmd.dpmodel.neighbor.nlist.apply_pair_exclusion_nlist`.
            To preserve vacancies without backfilling, select at most
            ``sum(sel)`` candidates before clearing excluded slots. Providers
            overriding build must apply these exclusions before returning.

        Returns
        -------
        extended_coord
            Local and periodic image coordinates with shape (nf, nall, 3).
        extended_atype
            Local and periodic image types with shape (nf, nall).
        nlist
            Candidate rows with shape (nf, nloc, nnei), indexing the extended
            atoms. A value of -1 denotes a vacant slot.
        mapping
            Local owner of each extended atom with shape (nf, nall).
        """
        positions, types, rows, owners = self._build(coord, atype, box, rcut, sel)
        rows = apply_pair_exclusion_nlist(rows, types, pair_excl)
        return positions, types, rows, owners

    def _build(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        rcut: float,
        sel: list[int],
    ) -> tuple[Array, Array, Array, Array]:
        """Select geometric candidates before model-level pair exclusions."""
        raise NotImplementedError
