# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import (
    Iterable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
)
from deepmd.tensors.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_take_along_axis,
    xp_take_first_n,
    xp_type_indices,
)


def _saved_mask(
    state_dict: dict, prefix: str, target: torch.Tensor
) -> torch.Tensor | None:
    """Read a binary keep table. PyTorch reports missing or mismatched tensors."""
    saved = state_dict.get(prefix + "type_mask")
    if not isinstance(saved, torch.Tensor) or saved.shape != target.shape:
        return None
    table = saved.cpu()
    if not torch.equal(table, table.bool()):
        raise ValueError(f"{prefix}type_mask must contain only zeros and ones.")
    return table


def _type_table(table: np.ndarray, like: Array | None) -> Array:
    """Place a newly enabled exclusion on its parent's device."""
    if like is None:
        return table
    xp = array_api_compat.array_namespace(like)
    return xp.asarray(table, device=array_api_compat.device(like))


def _check_type(index: int, ntypes: int) -> None:
    if (
        not isinstance(index, (int, np.integer))
        or isinstance(index, bool)
        or not 0 <= index < ntypes
    ):
        raise ValueError(
            f"Excluded type must be an integer in [0, {ntypes}), got {index!r}"
        )


def pair_keep_table(
    ntypes: int, exclude_types: Iterable[tuple[int, int]]
) -> np.ndarray:
    """Return a symmetric boolean table of allowed type pairs."""
    keep = np.ones((ntypes, ntypes), dtype=bool)
    for first, second in exclude_types:
        _check_type(first, ntypes)
        _check_type(second, ntypes)
        keep[first, second] = keep[second, first] = False
    return keep


class AtomExclusions(Module):
    """Look up the keep mask for each atom type."""

    type_mask: Array

    def __init__(
        self,
        ntypes: int,
        exclude_types: Iterable[int] = (),
        *,
        like: Array | None = None,
    ) -> None:
        super().__init__()
        self.reinit(ntypes, exclude_types, like=like)

    def reinit(
        self,
        ntypes: int,
        exclude_types: Iterable[int],
        *,
        like: Array | None = None,
    ) -> None:
        """Rebuild the table on its current device or the device of ``like``."""
        excluded = tuple(exclude_types)
        type_mask = np.ones(ntypes, dtype=np.int32)
        for index in excluded:
            _check_type(index, ntypes)
            type_mask[index] = 0
        set_buffer(self, "type_mask", _type_table(type_mask, like))
        self.ntypes = ntypes
        self._exclude_types = excluded

    def get_exclude_types(self) -> list[int]:
        """Return a copy of the configured excluded atom types."""
        return list(self._exclude_types)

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
        atype = xp_type_indices(atype)
        xp = array_api_compat.array_namespace(atype)
        table = xp_asarray_nodetach(
            xp, self.type_mask, device=array_api_compat.device(atype)
        )
        return xp.reshape(xp.take(table, xp.reshape(atype, (-1,)), axis=0), atype.shape)

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        table = _saved_mask(state_dict, prefix, self.type_mask)
        if table is not None:
            excluded = (table == 0).nonzero().flatten().tolist()
            if set(excluded) != set(self._exclude_types):
                self._exclude_types = tuple(excluded)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class PairExclusions(Module):
    """Symmetric exclusions for neighbor rows and graph edges.

    Membership tests identify excluded pairs. Both mask queries return
    one for allowed pairs and zero for excluded pairs.
    """

    type_mask: Array

    def __init__(
        self,
        ntypes: int,
        exclude_types: Iterable[tuple[int, int]] = (),
        *,
        like: Array | None = None,
    ) -> None:
        super().__init__()
        self.reinit(ntypes, exclude_types, like=like)

    def reinit(
        self,
        ntypes: int,
        exclude_types: Iterable[tuple[int, int]],
        *,
        like: Array | None = None,
    ) -> None:
        """Rebuild both type axes without replacing the exclusion module."""
        ordered = tuple(
            pair.copy() if isinstance(pair, list) else tuple(pair)
            for pair in exclude_types
        )
        # Only real types can be excluded. The final row and column of
        # the stored table represent the padding type of vacant slots.
        table = np.ones((ntypes + 1, ntypes + 1), dtype=np.int32)
        table[:ntypes, :ntypes] = pair_keep_table(ntypes, ordered)
        set_buffer(self, "type_mask", _type_table(table.reshape(-1), like))
        self.ntypes = ntypes
        self._ordered_pairs = ordered
        self._exclude_types = frozenset(
            pair for i, j in ordered for pair in ((i, j), (j, i))
        )

    @property
    def ordered_pairs(self) -> list[tuple[int, int]]:
        """Return immutable pair keys in the declared order and orientation."""
        return [(i, j) for i, j in self._ordered_pairs]

    @property
    def input_pairs(self) -> list[tuple[int, int]]:
        """Copy each pair in its original list or tuple representation."""
        return [pair[:] for pair in self._ordered_pairs]

    @property
    def table(self) -> Array:
        """View the keep mask on both type axes, including the padding type."""
        xp = array_api_compat.array_namespace(self.type_mask)
        return xp.reshape(self.type_mask, (self.ntypes + 1, self.ntypes + 1))

    @property
    def excluded_pair_count(self) -> int:
        """Count distinct ordered pairs, including both directions."""
        return len(self._exclude_types)

    def get_exclude_types(self) -> set[tuple[int, int]]:
        """Return both directions of each excluded pair."""
        return set(self._exclude_types)

    def _type_indices(self, atype: Array) -> Array:
        """All negative type sentinels share the padding row of the pair table."""
        xp = array_api_compat.array_namespace(atype)
        indices = xp_type_indices(atype)
        return xp.where(indices < 0, self.ntypes, indices)

    def type_keep_mask(self, center: Array, neighbor: Array) -> Array:
        """Return the int32 keep mask for broadcastable nonnegative type indices."""
        xp = array_api_compat.array_namespace(center)
        index = center * (self.ntypes + 1) + neighbor
        table = xp_asarray_nodetach(
            xp, self.type_mask, device=array_api_compat.device(center)
        )
        values = xp.take(table, xp.reshape(index, (-1,)), axis=0)
        return xp.reshape(values, index.shape)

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
            pairs and one for all other pairs. Vacant slots return one.
            Their neighbor indices determine whether they are valid.
        """
        xp = array_api_compat.array_namespace(nlist, atype_ext)
        if not self._exclude_types:
            return xp.ones_like(nlist, dtype=xp.int32)
        nf, nloc, nnei = nlist.shape
        nall = atype_ext.shape[1]
        atype_ext = self._type_indices(atype_ext)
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
        type_i = xp_take_first_n(atype_ext, 1, nloc)
        nlist_for_type = xp.where(nlist == -1, xp.full_like(nlist, nall), nlist)
        # Per-frame gathers keep nall == nloc valid in exported nonperiodic
        # graphs without a symbolic constraint between the two widths.
        nlist_for_gather = xp.reshape(nlist_for_type, (nf, nloc * nnei))
        type_j = xp_take_along_axis(ae, nlist_for_gather, axis=1)
        type_j = xp.reshape(type_j, (nf, nloc, nnei))
        return self.type_keep_mask(type_i[:, :, None], type_j)

    def apply_to_rows(self, rows: Array, types: Array) -> Array:
        """Clear excluded pairs in dense rows indexed into the extended types."""
        if not self._exclude_types:
            return rows
        xp = array_api_compat.array_namespace(rows, types)
        return xp.where(self(rows, types) == 1, rows, xp.full_like(rows, -1))

    def edge_keep_mask(self, edge_index: Array, atype: Array) -> Array:
        """Return the type-pair keep mask for graph edges.

        Parameters
        ----------
        edge_index
            Neighbor and center indices with shape (2, E).
        atype
            Flat node types with shape (N,). Negative types denote padding
            and cannot form an excluded pair.

        Returns
        -------
        Array
            An int32 mask with shape (E,), one for allowed pairs and zero
            for excluded pairs. A graph also requires a valid edge slot.
        """
        xp = array_api_compat.array_namespace(atype)
        if not self._exclude_types:
            return xp.ones(
                (edge_index.shape[1],),
                dtype=xp.int32,
                device=array_api_compat.device(atype),
            )
        atype = self._type_indices(atype)
        src_t = xp.take(atype, edge_index[0, :], axis=0)
        dst_t = xp.take(atype, edge_index[1, :], axis=0)
        return self.type_keep_mask(dst_t, src_t)

    def __contains__(self, item: tuple[int, int]) -> bool:
        return item in self._exclude_types

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Keep the empty-mask shortcut and portable record consistent with the table."""
        table = _saved_mask(state_dict, prefix, self.type_mask)
        if table is not None:
            table = table.reshape(self.ntypes + 1, -1)
            if not torch.equal(table, table.T) or not table[-1].all():
                raise ValueError(
                    f"{prefix}type_mask must be symmetric and allow padding."
                )
            excluded = frozenset((i, j) for i, j in (table == 0).nonzero().tolist())
            # Retain input order where available. A symmetric table alone
            # specifies neither the order nor the orientation of a pair.
            added = excluded - self._exclude_types
            self._ordered_pairs = (
                *(pair for pair in self._ordered_pairs if tuple(pair) in excluded),
                *sorted((i, j) for i, j in added if i <= j),
            )
            self._exclude_types = excluded
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def apply_pair_exclusion_nlist(
    nlist: Array,
    atype_ext: Array,
    pair_excl: "PairExclusions | None",
) -> Array:
    """Apply model-level pair-type exclusion to a dense neighbor list.

    Replaces excluded neighbor entries with ``-1`` so that downstream
    descriptors see them as empty slots.  Identity (returns ``nlist``
    unchanged) when *pair_excl* is ``None`` or its exclude-types list is
    empty.

    This is the nlist-representation counterpart of
    :func:`deepmd.dpmodel.neighbor.local.graph.apply_pair_exclusion`.

    Parameters
    ----------
    nlist : Array
        Dense neighbor list of shape ``(nf, nloc, nnei)``.  Entries equal
        to ``-1`` indicate empty / padding slots.
    atype_ext : Array
        Extended atom types of shape ``(nf, nall)``.
    pair_excl : PairExclusions or None
        Exclusion mask object, or ``None`` / empty to skip.

    Returns
    -------
    Array
        Neighbor list of the same shape with excluded entries set to ``-1``.
        Erasing ``-1`` entries a second time is a no-op (idempotent).

    Notes
    -----
    The provider applies model-level exclusions once before conversion to
    graph edges. Descriptor-level exclusions act on the selected slots.
    """
    return nlist if pair_excl is None else pair_excl.apply_to_rows(nlist, atype_ext)
