# SPDX-License-Identifier: LGPL-3.0-or-later
"""Image slots, atom identities and candidate declarations."""

from typing import (
    TYPE_CHECKING,
    NamedTuple,
    Protocol,
)

import numpy as np

from deepmd.atomistic.quantities import (
    Array,
    QuantitySpec,
)

if TYPE_CHECKING:
    import torch

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )


class ImageRows(NamedTuple):
    """Counts of real image pairs by center, omitting any unsearched rows.

    The source stream excludes padding and central self pairs. A known
    width bounds every row, including after stable grouping by center.
    """

    counts: Array
    destination_sorted: bool
    width: int | None = None


class ImageEdges(NamedTuple):
    """Physical image pairs with flat center and owner indices.

    Centers index the node axis with shape (N, 3). Each source retains its
    image coordinate even when several images have the same owner.
    """

    centers: Array
    dst: Array
    src: Array
    images: Array
    image_shifts: Array | None = None
    """Integer shifts of source images relative to their wrapped centers."""
    stable_ids: Array | None = None
    """Persistent physical atom IDs in flat slot order for resolving ties."""
    rows: ImageRows | None = None


class SelectedSlots(NamedTuple):
    """Physical slots supplied in model order, including any existing holes.

    Each index in slots addresses the extended image table. Only the owner
    mapping folds images back to the local atom axis. The supplied order
    and vacancies describe a mixed parent row. Model pair exclusions may
    clear additional slots without changing any surviving position.
    """

    positions: Array
    types: Array
    slots: Array
    owners: Array


class SelectedTypeSlots(SelectedSlots):
    """Final species blocks in the model's type order, including all vacancies."""

    __slots__ = ()


def validate_selected_shape(
    offsets: "torch.Tensor",
    source: "torch.Tensor",
    image_shifts: "torch.Tensor",
    types: "torch.Tensor",
    neighbor_slots: tuple[int, ...],
) -> None:
    """Check selected tensor metadata without reading device values."""
    import torch

    for value in (offsets, source, image_shifts):
        if (
            not isinstance(value, torch.Tensor)
            or value.device != types.device
            or value.dtype != torch.int64
        ):
            raise ValueError(f"Selected rows require int64 on {types.device}")
    nf, width = types.shape
    limit = sum(neighbor_slots)
    if (
        offsets.ndim != 1
        or source.ndim != 1
        or image_shifts.shape != (source.shape[0], 3)
    ):
        raise ValueError("Expected selected offsets, sources and one 3D shift per slot")
    torch._check(
        offsets.shape[0] == nf * width + 1,
        lambda: "Expected one selected row per atom slot",
    )
    torch._check(
        source.shape[0] == nf * width * limit,
        lambda: "Selected record count does not match the declared row width",
    )


def validate_selected_rows(
    offsets: "torch.Tensor",
    source: "torch.Tensor",
    image_shifts: "torch.Tensor",
    types: "torch.Tensor",
    periodic: bool,
    neighbor_slots: tuple[int, ...],
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Check fixed rows and return flat center and safe source indices.

    The three int64 tensors share the device of the rectangular atom types
    with shape (F, S). Every center has W = sum(neighbor_slots) records.
    A single capacity denotes a mixed row. Each additional capacity denotes
    a separate species block. Vacancies gather their own center.
    """
    import torch

    from deepmd.tensors.array_api import (
        xp_check_all,
    )

    validate_selected_shape(offsets, source, image_shifts, types, neighbor_slots)
    width = types.shape[1]
    limit = sum(neighbor_slots)
    rows = torch.arange(offsets.shape[0], dtype=torch.int64, device=types.device)
    index = torch.arange(source.shape[0], dtype=torch.int64, device=types.device)
    # Nonnegative record indices allow truncating integer division. It keeps
    # the row index explicit before vectorized gather bounds checks in Inductor.
    dst = torch.div(index, limit, rounding_mode="trunc")
    hole = source == -1
    # Validate all values together, substituting the center before any
    # gather so even a malformed index is safe on asynchronous devices.
    width = torch.sym_max(width, 1)
    local = (source >= 0) & (source // width == dst // width)
    src = torch.where(local, source, dst)
    zero = (image_shifts == 0).all(dim=1)
    flat = types.flatten()
    species = flat[src]
    checks = [
        (offsets == rows * limit).all(),
        (hole | local).all(),
        (zero | ~hole if periodic else zero).all(),
        (hole | ((flat[dst] >= 0) & (species >= 0))).all(),
    ]
    if len(neighbor_slots) > 1:
        ends = source.new_tensor(neighbor_slots).cumsum(0)
        expected = torch.searchsorted(ends, index % limit, right=True)
        checks.append((hole | (species == expected)).all())
    xp_check_all(
        torch.stack(checks),
        "Invalid selected rows: check fixed offsets, same-frame sources, zero "
        "shifts for vacancies and open frames, real endpoints and type blocks",
    )
    return dst, src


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


class _RowExclusions(Protocol):
    def apply_to_rows(self, rows: Array, types: Array) -> Array:
        """Clear excluded slots without reordering or backfilling the row."""
        ...


class ImageTable(Protocol):
    """A provider can expose pairs directly or materialize an extended table."""

    def images(self) -> ImageEdges: ...

    def extended(
        self, atype: Array, rcut: float, limit: int
    ) -> tuple[Array, Array, Array, Array]: ...


class NeighborList:
    """Strategy that builds the extended neighbor environment from local atoms.

    Implementations may retain candidate pairs and search storage across
    calls. Each build evaluates the current coordinates at the cutoff and
    mixed limit supplied by the model.
    """

    def candidates(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        rcut: float,
        sel: list[int],
    ) -> ImageEdges | tuple[Array, Array, Array, Array]:
        """Supply directed image pairs or an extended table for local selection.

        Pair providers use the requested width only to reserve storage.
        Table providers may mark explicitly assigned mixed or species slots
        with SelectedSlots or SelectedTypeSlots, respectively.
        """
        # A custom build defines its own row order and vacancies.
        if type(self).build is not NeighborList.build:
            return self.build(coord, atype, box, rcut, sel)
        result = self._build(coord, atype, box, rcut, sel)
        return result if isinstance(result, tuple) else result.images()

    def build(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        rcut: float,
        sel: list[int],
        *,
        pair_excl: _RowExclusions | None = None,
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
        pair_excl
            Optional model rule that sets excluded slots to ``-1``.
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
        result = self._build(coord, atype, box, rcut, sel)
        if not isinstance(result, tuple):
            result = result.extended(atype, rcut, sum(sel))
        if pair_excl is None:
            return result
        positions, types, rows, owners = result
        rows = pair_excl.apply_to_rows(rows, types)
        if isinstance(result, SelectedSlots):
            return result._replace(slots=rows)
        return positions, types, rows, owners

    def _build(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        rcut: float,
        sel: list[int],
    ) -> ImageTable | tuple[Array, Array, Array, Array]:
        """Select geometric candidates before model-level pair exclusions."""
        raise NotImplementedError
