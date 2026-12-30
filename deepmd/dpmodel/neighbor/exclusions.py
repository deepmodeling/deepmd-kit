# SPDX-License-Identifier: LGPL-3.0-or-later

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_take_along_axis,
    xp_take_first_n,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.common import (
    NativeOP,
)


def _type_table(table: np.ndarray, like: Array | None) -> Array:
    """Place a newly enabled exclusion on its parent's device."""
    if like is None:
        return table
    xp = array_api_compat.array_namespace(like)
    return xp.asarray(table, device=array_api_compat.device(like))


class AtomExcludeMask(NativeOP):
    """Look up the keep mask for each atom type."""

    type_mask: Array

    def __init__(
        self,
        ntypes: int,
        exclude_types: list[int] = [],
        *,
        like: Array | None = None,
    ) -> None:
        self.reinit(ntypes, exclude_types, like=like)

    def reinit(
        self, ntypes: int, exclude_types: list[int], *, like: Array | None = None
    ) -> None:
        """Rebuild the table on its current device or the device of ``like``."""
        self.ntypes = ntypes
        self.exclude_types = list(exclude_types)
        type_mask = np.array(
            [1 if tt_i not in self.exclude_types else 0 for tt_i in range(ntypes)],
            dtype=np.int32,
        )
        set_buffer(self, "type_mask", _type_table(type_mask, like))

    def get_exclude_types(self) -> list[int]:
        return self.exclude_types

    def get_type_mask(self) -> Array:
        return self.type_mask

    def call(self, atype: Array) -> Array:
        """Return a keep mask for a frame batch or flat node axis.

        Parameters
        ----------
        atype
            Atom types with shape (nf, natom) or (N,).

        Returns
        -------
        Array
            An int32 mask with the shape of ``atype``, zero for excluded
            types and one for all other types.
        """
        xp = array_api_compat.array_namespace(atype)
        table = xp_asarray_nodetach(
            xp, self.type_mask, device=array_api_compat.device(atype)
        )
        return xp.reshape(xp.take(table, xp.reshape(atype, (-1,)), axis=0), atype.shape)


class PairExcludeMask(NativeOP):
    """Look up symmetric type exclusions for neighbor rows and graph edges."""

    type_mask: Array

    def __init__(
        self,
        ntypes: int,
        exclude_types: list[tuple[int, int]] = [],
        *,
        like: Array | None = None,
    ) -> None:
        self.reinit(ntypes, exclude_types, like=like)

    def reinit(
        self,
        ntypes: int,
        exclude_types: list[tuple[int, int]],
        *,
        like: Array | None = None,
    ) -> None:
        """Rebuild both type axes without replacing the exclusion module."""
        self.ntypes = ntypes
        self.exclude_types = set()
        for tt in exclude_types:
            assert len(tt) == 2
            self.exclude_types.add((tt[0], tt[1]))
            self.exclude_types.add((tt[1], tt[0]))
        # The final row and column represent the padding type of empty slots.
        type_mask = np.array(
            [
                [
                    1 if (tt_i, tt_j) not in self.exclude_types else 0
                    for tt_i in range(ntypes + 1)
                ]
                for tt_j in range(ntypes + 1)
            ],
            dtype=np.int32,
        )
        set_buffer(self, "type_mask", _type_table(type_mask.reshape(-1), like))

    def get_exclude_types(self) -> set[tuple[int, int]]:
        return self.exclude_types

    def call(self, nlist: Array, atype_ext: Array) -> Array:
        """Return the keep mask for dense neighbor rows.

        Parameters
        ----------
        nlist
            Neighbor indices with shape (nf, nloc, nnei).
        atype_ext
            The extended atom types with shape (nf, nall).

        Returns
        -------
        Array
            An int32 mask with the shape of ``nlist``, zero for excluded
            pairs and one for all other pairs.
        """
        xp = array_api_compat.array_namespace(nlist, atype_ext)
        if len(self.exclude_types) == 0:
            return xp.ones_like(nlist, dtype=xp.int32)
        nf, nloc, nnei = nlist.shape
        nall = atype_ext.shape[1]
        # Empty slots point at an extra atom of type ntypes in each frame.
        ae = xp.concat(
            [
                atype_ext,
                xp.full(
                    (nf, 1),
                    self.ntypes,
                    dtype=atype_ext.dtype,
                    device=array_api_compat.device(atype_ext),
                ),
            ],
            axis=-1,
        )
        type_i = xp.reshape(xp_take_first_n(atype_ext, 1, nloc), (nf, nloc)) * (
            self.ntypes + 1
        )
        nlist_for_type = xp.where(nlist == -1, xp.full_like(nlist, nall), nlist)
        # Gather neighbor types using xp_take_along_axis along axis=1.
        # This avoids flat (nf*(nall+1),) indexing that creates Ne(nall, nloc)
        # constraints in torch.export, breaking NoPbc (nall == nloc).
        nlist_for_gather = xp.reshape(nlist_for_type, (nf, nloc * nnei))
        type_j = xp_take_along_axis(ae, nlist_for_gather, axis=1)
        type_j = xp.reshape(type_j, (nf, nloc, nnei))
        type_ij = type_i[:, :, None] + type_j
        table = xp_asarray_nodetach(
            xp, self.type_mask, device=array_api_compat.device(nlist)
        )
        return xp.reshape(
            xp.take(table, xp.reshape(type_ij, (-1,)), axis=0), nlist.shape
        )

    def build_edge_exclude_mask(self, edge_index: Array, atype: Array) -> Array:
        """Graph-native pair exclusion: per-edge keep mask (1 keep, 0 exclude).

        Parameters
        ----------
        edge_index
            (2, E) [src, dst]; src = neighbor, dst = center; into [0, N).
        atype
            (N,) flat local node types (clamped >= 0).

        Returns
        -------
        mask
            (E,) int. ``type_mask[atype[dst]*(ntypes+1) + atype[src]]``.

        """
        xp = array_api_compat.array_namespace(atype)
        if len(self.exclude_types) == 0:
            return xp.ones(
                (edge_index.shape[1],),
                dtype=xp.int32,
                device=array_api_compat.device(atype),
            )
        src_t = xp.take(atype, edge_index[0, :], axis=0)
        dst_t = xp.take(atype, edge_index[1, :], axis=0)
        type_ij = dst_t * (self.ntypes + 1) + src_t
        table = xp_asarray_nodetach(
            xp, self.type_mask, device=array_api_compat.device(atype)
        )
        return xp.take(table, type_ij, axis=0)

    def __contains__(self, item: tuple[int, int]) -> bool:
        return item in self.exclude_types
