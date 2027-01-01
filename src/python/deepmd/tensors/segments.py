# SPDX-License-Identifier: LGPL-3.0-or-later
"""Boundaries and row selections of concatenated frames."""

from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    import torch

type Array = np.ndarray | torch.Tensor


def check_offsets(offsets: Array, name: str, total: int | None, count: int) -> None:
    """Check all boundaries before indexing concatenated rows."""
    if count < 1:
        raise ValueError(f"{name} must describe at least one frame")
    if offsets.shape != (count + 1,):
        raise ValueError(f"{name} must have {count + 1} entries, got {offsets.shape}")
    message = f"{name} must be nondecreasing integers starting at 0"
    if total is not None:
        message += f" and ending at {total}"
    if isinstance(offsets, np.ndarray):
        if (
            offsets.dtype.kind not in "iu"
            or offsets[0] != 0
            or (total is not None and offsets[-1] != total)
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError(message)
        return
    import torch

    if offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError(message)
    if offsets.device.type != "meta":
        # Check the complete boundary vector once, before any segment is used.
        valid = (offsets[0] == 0) & (offsets[1:] >= offsets[:-1]).all()
        if total is not None:
            valid = valid & (offsets[-1] == total)
        torch._check_tensor_all_with(ValueError, valid, lambda: message)


def segments(
    offsets: Array | None, indices: slice | np.ndarray
) -> tuple[slice | Array | None, Array | None]:
    """Gather concatenated rows and retain repeated and zero-length segments."""
    if offsets is None:
        return None, None
    if (
        isinstance(offsets, np.ndarray)
        and isinstance(indices, slice)
        and indices.step in (None, 1)
    ):
        first, stop, _ = indices.indices(len(offsets) - 1)
        if first >= stop:
            raise ValueError("Expected at least one frame")
        span = slice(offsets[first], offsets[stop])
        return span, offsets[first : stop + 1] - offsets[first]
    starts = offsets[:-1][indices]
    sizes = offsets[1:][indices] - starts
    if isinstance(offsets, np.ndarray):
        sizes = sizes.astype(np.int64, copy=False)
        starts = starts.astype(np.int64, copy=False)
        boundaries = np.cumsum(np.r_[0, sizes])
        index = np.arange(boundaries[-1], dtype=np.int64) + np.repeat(
            starts - boundaries[:-1], sizes
        )
    else:
        import torch

        boundaries = torch.cat((offsets[:1], sizes.cumsum(0)))
        shifts = torch.repeat_interleave(starts - boundaries[:-1], sizes)
        index = (
            torch.arange(len(shifts), device=offsets.device, dtype=torch.int64) + shifts
        )
    return index, boundaries
