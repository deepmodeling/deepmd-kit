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

# Atom type written into the padded slots of a mixed-nloc batch. A phantom
# atom occupies a tensor slot but no physical site: the neighbor list gives it
# no neighbors, the atomic model zeroes its output, and the loss masks it out.
PHANTOM_ATOM_TYPE = -1


def _pad_fill_value(key: str) -> int:
    """Return the value written into the padded tail of one per-atom field.

    Atom types use the phantom sentinel so that downstream code recognizes the
    slot as unoccupied; every other per-atom field is zeroed, which keeps
    padded rows neutral in the sums and masked reductions that consume them.
    """
    return PHANTOM_ATOM_TYPE if key == "atype" else 0


@dataclass(frozen=True)
class BatchLayout:
    """Where each frame's per-atom rows sit on a decoded batch's leading axis.

    Two layouts serve the two shapes a model's node axis can take.

    The **rectangular** layout gives every frame a row of the batch-wide atom
    count and pads the tail of the shorter ones with phantom atoms, which is
    what a model reading an ``(nf, nloc, ...)`` node axis requires. The
    **ragged** layout concatenates the frames instead, so nothing is padded and
    the model reads a flat node axis paired with ``n_node``. Frame-level
    fields are stacked on the frame axis either way.

    Attributes
    ----------
    n_node : numpy.ndarray
        Atom counts with shape ``(nf,)``. Counts include stored slots during
        decoding. Ragged batches exclude phantom slots after compaction.
    strides : dict[str, int]
        Leading-axis entries per atom of each per-atom field.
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

    def prefix_length(self, key: str, frames: int) -> int:
        """Count leading-axis entries filled by the first ``frames`` records."""
        if self.ragged and key in self.strides:
            return int(self._offset[frames]) * self.strides[key]
        return frames

    def field_length(self, key: str) -> int:
        """Return the leading-axis length one per-atom field is allocated."""
        stride = self.strides[key]
        if self.ragged:
            return int(self._offset[-1]) * stride
        return self.width * stride

    def frame_index(
        self, row: int, key: str, shape: tuple[int, ...], frame_id: int
    ) -> Any:
        """Return the index selecting one frame's rows of a per-atom field.

        Rectangular batches carry a frame axis, so the rows of frame ``row``
        are the head of its own row; ragged batches carry none, and the rows
        are a run at the frame's offset.
        """
        stride = self.strides[key]
        nloc = int(self.n_node[row])
        length = nloc * stride
        # NumPy would otherwise broadcast a single row across all atoms,
        # including for the frame used to allocate a worker's chunk.
        if not shape or shape[0] != length:
            raise ValueError(
                f"LMDB field {key!r} in frame {frame_id} has "
                f"{shape[0] if shape else 0} rows. Expected {length} rows "
                f"for {nloc} atoms at {stride} rows per atom."
            )
        if not self.ragged:
            return (row, slice(0, length))
        start = int(self._offset[row]) * stride
        return slice(start, start + length)
