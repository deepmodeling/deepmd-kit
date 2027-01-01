# SPDX-License-Identifier: LGPL-3.0-or-later
"""External image coordinates and candidate rows for bounded neighborhoods."""

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
    )


class SelectedSlots(NamedTuple):
    """Physical slots supplied in model order, including any existing holes.

    Each index in slots addresses the extended image table. Only the owner
    mapping folds images back to the local atom axis. The supplied order
    and vacancies are independent of row width. Model pair exclusions may
    clear additional slots without changing any surviving position.
    """

    positions: Array
    types: Array
    slots: Array
    owners: Array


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
        pair_excl: "PairExclusions | None" = None,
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
            The mixed limit is the sum of the per-type quotas. Graph
            construction requests candidates without pair exclusions and
            applies the model exclusions after the mixed limit.
        pair_excl : PairExclusions or None, optional
            When provided, excluded type pairs are erased from the returned
            neighbor list (entries set to ``-1``) by calling
            :func:`~deepmd.dpmodel.neighbor.nlist.apply_pair_exclusion_nlist`.
            To preserve vacancies without backfilling, select at most
            ``sum(sel)`` candidates before clearing excluded slots. Providers
            supplying physical slots return a :class:`SelectedSlots` to
            preserve the order and any existing vacancies.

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
