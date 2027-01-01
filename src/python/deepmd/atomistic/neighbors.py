# SPDX-License-Identifier: LGPL-3.0-or-later
"""Image slots, atom identities and candidate declarations."""

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np

from deepmd.atomistic.quantities import (
    Array,
    QuantitySpec,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    apply_pair_exclusion_nlist,
)

if TYPE_CHECKING:
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.neighbor.local.exclusions import (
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


def stable_id_rows(ids: Array, nframes: int, slots: int) -> Array:
    """Resolve shared or flattened atom IDs to one row per frame."""
    if ids.shape == (nframes, slots):
        return ids
    if ids.shape == (slots,):
        if isinstance(ids, np.ndarray):
            return np.broadcast_to(ids, (nframes, slots))
        return ids.expand(nframes, slots)
    if ids.shape == (nframes * slots,):
        return ids.reshape(nframes, slots)
    raise ValueError("Expected one stable atom ID per frame and slot")


def original_first_types(
    frames: "AtomicFrames",
    stable_ids: Array | None,
    ntypes: int,
    *,
    layout: str,
) -> Array:
    """Resolve the first slot of each original frame on the execution device.

    A complete batch without explicit IDs is in original order. Otherwise
    the host supplies one index per frame with shape (frames, 1), even for
    an empty domain. Stable IDs identify atoms but do not encode slot order.
    """
    import torch

    field = frames.conditions.get("first_atom_type")
    if field is None:
        # A complete frame without slots has no first atom. Zero indexes the
        # placeholder type of its inactive rows. An empty domain can still
        # be part of a nonempty frame and must receive its original type.
        if layout == "candidates" and frames.positions.shape[-2] == 0:
            return frames.atom_types.new_zeros((frames.nframes, 1), dtype=torch.int64)
        if stable_ids is not None or layout == "domain":
            raise ValueError("Provide first_atom_type from the original physical frame")
        types = frames.atom_types.expand(frames.nframes, -1)
        return types[:, :1].to(torch.int64).clamp_min(0)
    values = field.values
    if (
        field.frame_present is not None
        or field.row_present is not None
        or not isinstance(values, torch.Tensor)
        or values.dtype != torch.int64
        or values.device != frames.positions.device
        or values.shape != (frames.nframes, 1)
    ):
        raise ValueError("Expected first_atom_type as int64 with shape (frames, 1)")
    torch._check_tensor_all_with(
        ValueError,
        (values >= 0) & (values < ntypes),
        lambda: "first_atom_type must index the model type map",
    )
    return values


def candidate_specs(*, stable_ids: bool) -> dict[str, QuantitySpec]:
    """Describe directed candidate images over the flattened frame slots."""
    specs = {
        "offsets": QuantitySpec(("center_offsets",), "1", "index"),
        "source": QuantitySpec(("edge",), "1", "index"),
        "image_shifts": QuantitySpec(("edge", "xyz"), "1", "index"),
    }
    if stable_ids:
        specs["stable_ids"] = QuantitySpec(("atom",), "1", "index")
    return specs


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
            :func:`~deepmd.dpmodel.neighbor.local.exclusions.apply_pair_exclusion_nlist`.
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
