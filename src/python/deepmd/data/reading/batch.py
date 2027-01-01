# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame selections, observed values and aligned batch metadata."""

from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    Array,
    ObservedValues,
)


def _indices(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    indices = np.asarray(values)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= 2**63)
    ):
        raise ValueError(f"{name} must contain nonnegative integer indices")
    return indices.astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True)
class FrameSelection:
    """Identify each draw by source occurrence, original frame and request order."""

    source_index: int | np.ndarray
    frame_indices: range | Sequence[int] | np.ndarray
    request_positions: np.ndarray | None = None

    def __post_init__(self) -> None:
        if isinstance(self.frame_indices, range):
            if self.frame_indices and not all(
                0 <= value < 2**63
                for value in (self.frame_indices[0], self.frame_indices[-1])
            ):
                raise ValueError(
                    "Frame indices must be nonnegative signed 64-bit integers"
                )
        else:
            object.__setattr__(
                self, "frame_indices", _indices(self.frame_indices, "frame_indices")
            )
        if isinstance(self.source_index, (int, np.integer)):
            if isinstance(self.source_index, bool) or self.source_index < 0:
                raise ValueError("source_index must be a nonnegative integer")
            object.__setattr__(self, "source_index", int(self.source_index))
        else:
            self._bind_indices("source_index")
        if self.request_positions is not None:
            self._bind_indices("request_positions")

    def _bind_indices(self, name: str) -> None:
        indices = _indices(getattr(self, name), name)
        if len(indices) != len(self):
            raise ValueError(f"Expected {len(self)} {name} entries, got {len(indices)}")
        object.__setattr__(self, name, indices)

    def __len__(self) -> int:
        return len(self.frame_indices)

    def describe(self, row: int, paths: Sequence[Path] = ()) -> str:
        """Locate a selected row in the original source order."""
        index = self.source_index
        if not isinstance(index, int):
            index = index[row]
        source = f"source {index}"
        if paths:
            source += f" ({paths[index]})"
        return f"{source}, frame {self.frame_indices[row]}"

    def take(self, rows: slice | np.ndarray) -> "FrameSelection":
        """Select draws while preserving their positions in the original request."""
        sources = self.source_index
        indices = self.frame_indices
        if isinstance(rows, slice):
            selected = np.asarray(range(len(self))[rows], dtype=np.int64)
        else:
            rows = np.asarray(rows)
            if rows.dtype == np.bool_:
                if rows.shape != (len(self),):
                    raise IndexError(f"Expected {len(self)} selection flags")
                rows = np.flatnonzero(rows)
            selected = _indices(rows, "rows")
            if (selected >= len(self)).any():
                raise IndexError(f"Selection index outside [0, {len(self)})")
        # A range may span an entire source. Only expand the requested draws.
        if isinstance(indices, range) and not isinstance(rows, slice):
            frames = indices.start + selected * indices.step
        else:
            frames = indices[rows]
        return FrameSelection(
            sources if isinstance(sources, int) else sources[rows],
            frames,
            selected
            if self.request_positions is None
            else self.request_positions[rows],
        )


@dataclass(frozen=True, slots=True)
class SampleBatch:
    """Selected frames and observations in the order requested by the caller."""

    selection: FrameSelection
    frames: AtomicFrames | None
    columns: Mapping[str, ObservedValues | None]
    eligible_frames: bool | Array = True
    source_slot_counts: Array | None = None

    def __post_init__(self) -> None:
        nframes = len(self.selection)
        if self.frames is not None and self.frames.nframes != nframes:
            raise ValueError(f"Expected {nframes} frames, got {self.frames.nframes}")
        if not isinstance(self.eligible_frames, bool) and (
            self.eligible_frames.shape != (nframes,)
            or str(self.eligible_frames.dtype) not in ("bool", "torch.bool")
        ):
            raise ValueError(f"Expected {nframes} boolean eligibility flags")
        if self.source_slot_counts is not None and self.source_slot_counts.shape != (
            nframes,
        ):
            raise ValueError(f"Expected {nframes} source slot counts")


class DataBatch(dict[str, Any]):
    """Carry source-specific execution context without adding model input fields."""

    def __init__(
        self,
        values: Mapping[str, Any],
        pair_filter_enabled: bool | None = None,
        *,
        per_atom_strides: Mapping[str, int] | None = None,
        selection: "FrameSelection | None" = None,
    ) -> None:
        super().__init__(values)
        self.selection = selection
        self.pair_filter_enabled = pair_filter_enabled
        self.per_atom_strides = per_atom_strides
