# SPDX-License-Identifier: LGPL-3.0-or-later
"""Rectangular and ragged atom-axis layouts."""

import dataclasses
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import numpy as np

from .fields import (
    _FRAME_LEVEL_KEYS,
    LmdbDecodeConfig,
)

# Atom type written into the padded slots of a mixed-nloc batch. A phantom
# atom occupies a tensor slot but no physical site: the neighbor list gives it
# no neighbors, the atomic model zeroes its output, and the loss masks it out.
PHANTOM_ATOM_TYPE = -1


def resolve_per_atom_keys(
    frame: dict[str, Any],
    config: LmdbDecodeConfig,
) -> frozenset[str]:
    """Return the fields of one frame whose leading axis is the atom axis.

    Classification is authoritative wherever possible: coordinates and atom
    types are per-atom by construction, and every registered data requirement
    declares whether it is ``atomic``. Only fields the loader has never been
    told about fall back to comparing their leading axis against the atom
    count, and the frame-level fields that DeePMD itself produces are excluded
    from that fallback so a coincidental shape match cannot misclassify them.

    Parameters
    ----------
    frame : dict[str, Any]
        One decoded frame in DeePMD data-system convention. ``coord`` anchors
        the atom axis: it is the one field present in every frame whose
        leading axis is the atom count.
    config : LmdbDecodeConfig
        Decoder state holding the registered data requirements.

    Returns
    -------
    frozenset[str]
        Names of the fields to pad along their leading axis.
    """
    nloc = frame["coord"].shape[0]
    keys = set(config.atom_strides)
    for key, value in frame.items():
        if (
            key in keys
            or key in _FRAME_LEVEL_KEYS
            or key in config.batch_fields
            or key.startswith("find_")
        ):
            continue
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == nloc:
            keys.add(key)
    return frozenset(keys & frame.keys())


def _pad_fill_value(key: str) -> int:
    """Return the value written into the padded tail of one per-atom field.

    Atom types use the phantom sentinel so that downstream code recognizes the
    slot as unoccupied; every other per-atom field is zeroed, which keeps
    padded rows neutral in the sums and masked reductions that consume them.
    """
    return PHANTOM_ATOM_TYPE if key == "atype" else 0


def per_atom_strides(
    frame: dict[str, Any],
    per_atom_keys: frozenset[str],
) -> dict[str, int]:
    """Return how many leading-axis entries each per-atom field spends per atom.

    Most per-atom fields carry one row per atom, so their leading axis is the
    atom count itself. A data requirement declared with ``repeat != 1`` is
    instead stored flat and atom-major, giving a leading axis of
    ``nloc * repeat``. Padding widens that axis by whole atoms either way, so
    the factor is all the padding logic needs to tell the two layouts apart.

    Parameters
    ----------
    frame : dict[str, Any]
        One decoded frame; ``coord`` anchors the atom count.
    per_atom_keys : frozenset[str]
        Fields to measure, as resolved by :func:`resolve_per_atom_keys`.

    Returns
    -------
    dict[str, int]
        Leading-axis entries per atom, keyed by field name.

    Raises
    ------
    ValueError
        If a field's leading axis is not a whole multiple of the atom count.
    """
    nloc = frame["coord"].shape[0]
    strides: dict[str, int] = {}
    for key in per_atom_keys:
        length = np.asarray(frame[key]).shape[0]
        if nloc == 0 or length % nloc:
            raise ValueError(
                f"LMDB field {key!r} has a leading axis of {length}, which is "
                f"not a whole number of entries per atom in a {nloc}-atom frame"
            )
        strides[key] = length // nloc
    return strides


@dataclass(frozen=True)
class BatchLayout:
    """Where each frame's per-atom rows sit on a decoded batch's leading axis.

    Two layouts serve the two shapes a model's node axis can take.

    The **rectangular** layout gives every frame a row of the batch-wide atom
    count and pads the tail of the shorter ones with phantom atoms, which is
    what a model reading an ``(nf, nloc, ...)`` node axis requires. The
    **ragged** layout concatenates the frames instead, so nothing is padded and
    the leading axis is the batch's real atom count; a model reading a flat
    node axis consumes that directly, paired with ``n_node``. Frame-level
    fields are stacked on the frame axis either way.

    Attributes
    ----------
    n_node : numpy.ndarray
        Real atom count of each frame of this decode, with shape ``(nf,)``.
    strides : dict[str, int]
        Leading-axis entries per atom of each per-atom field, as resolved by
        :func:`per_atom_strides`.
    ragged : bool
        Whether frames are concatenated rather than padded to a common width.
    width : int
        Atoms each frame occupies under the rectangular layout. It stays the
        width of the whole batch even where ``n_node`` covers one chunk of it,
        since chunks that padded to their own widths would not concatenate.
    draw : tuple[int, ...]
        Sampler key shared by every chunk of a logical batch.
    first_row : int
        Index of the first frame of this chunk in its unpartitioned batch.
    """

    n_node: np.ndarray
    strides: dict[str, int]
    ragged: bool
    width: int
    draw: tuple[int, ...] = ()
    first_row: int = 0

    def __post_init__(self) -> None:
        # Frame offsets on the ragged axis, in atoms. Held rather than summed
        # per lookup, since every field of every frame asks for one.
        object.__setattr__(
            self, "_offset", np.concatenate([[0], np.cumsum(self.n_node)])
        )

    @classmethod
    def over(
        cls,
        n_node: np.ndarray,
        strides: dict[str, int],
        *,
        ragged: bool,
        draw: tuple[int, ...] = (),
    ) -> "BatchLayout":
        """Return the layout of a batch holding the given per-frame counts."""
        return cls(
            n_node=n_node,
            strides=strides,
            ragged=ragged,
            width=int(n_node.max()) if n_node.size else 0,
            draw=draw,
        )

    def chunk(self, start: int, stop: int) -> "BatchLayout":
        """Return the layout of a contiguous run of this batch's frames."""
        return dataclasses.replace(
            self, n_node=self.n_node[start:stop], first_row=self.first_row + start
        )

    def compact_nodes(self, batch: dict[str, Any]) -> "BatchLayout":
        """Remove stored phantom slots on every flat node axis in source order."""
        if "atype" not in batch or batch["atype"].min(initial=0) >= 0:
            return self
        live = batch["atype"] >= 0
        prefix = np.concatenate([[0], np.cumsum(live)])
        counts = np.diff(prefix[self._offset])
        for key, stride in self.strides.items():
            if key in batch:
                rows = live if stride == 1 else np.repeat(live, stride)
                batch[key] = batch[key][rows]
        for key in ("natoms", "real_natoms_vec"):
            batch[key][:, :2] = counts[:, None]
        return dataclasses.replace(self, n_node=counts)

    def field_length(self, key: str) -> int:
        """Return the leading-axis length one per-atom field is allocated."""
        stride = self.strides[key]
        if self.ragged:
            return int(self.n_node.sum()) * stride
        return self.width * stride

    def frame_index(self, row: int, key: str) -> Any:
        """Return the index selecting one frame's rows of a per-atom field.

        Rectangular batches carry a frame axis, so the rows of frame ``row``
        are the head of its own row; ragged batches carry none, and the rows
        are a run at the frame's offset.
        """
        stride = self.strides[key]
        length = int(self.n_node[row]) * stride
        if not self.ragged:
            return (row, slice(0, length))
        start = int(self._offset[row]) * stride
        return slice(start, start + length)
