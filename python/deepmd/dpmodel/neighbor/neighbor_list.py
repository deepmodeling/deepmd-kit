# SPDX-License-Identifier: LGPL-3.0-or-later
"""External image coordinates and candidate rows for bounded neighborhoods."""

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.array_api import (
    Array,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


class NeighborList:
    """Strategy that builds the extended neighbor environment from local atoms.

    Implementations turn local coordinates into the extended representation: the
    coordinates and atom types of local-plus-ghost (periodic-image) atoms, a
    candidate neighbor list indexing the extended atoms, and a mapping from each
    extended atom to its local owner. Implementations may retain search storage
    and neighbor candidates, while ``rcut``/``sel`` are supplied by the model at
    call time. Returned geometry always describes the current coordinates.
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
            local coordinates, shape (nf, nloc, 3) or (nf, nloc*3).
        atype
            local atom types, shape (nf, nloc).
        box
            simulation cell, shape (nf, 3, 3) or (nf, 9); ``None`` for non-periodic.
        rcut
            cutoff radius.
        sel
            number of selected neighbors per type.
        pair_excl : PairExcludeMask or None, optional
            When provided, excluded type pairs are erased from the returned
            neighbor list (entries set to ``-1``) by calling
            :func:`~deepmd.dpmodel.neighbor.nlist.apply_pair_exclusion_nlist`.
            Subclasses are expected to apply this filter before returning.

        Returns
        -------
        extended_coord
            shape (nf, nall, 3).
        extended_atype
            shape (nf, nall).
        nlist
            Candidate rows with shape (nf, nloc, nnei), indexing the extended
            atoms. A value of -1 denotes a vacant slot.
        mapping
            shape (nf, nall), mapping each extended atom to its local owner.
        """
        raise NotImplementedError
