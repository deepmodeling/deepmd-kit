# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host-side topology searches for packed and rectangular batches."""

from collections.abc import (
    Callable,
)
from itertools import (
    pairwise,
)
from typing import (
    Any,
)

import numpy as np


def search_real_atoms(
    coord: Any, atype: Any, box: Any, n_node: Any, search: Callable
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Search each nonempty frame and restore its original local atom indices."""

    def _to_cpu_numpy(x: Any) -> np.ndarray:
        return np.asarray(x.detach().cpu()) if hasattr(x, "detach") else np.asarray(x)

    coord_np = _to_cpu_numpy(coord)
    atype_np = _to_cpu_numpy(atype)
    if n_node is None:
        if (
            coord_np.ndim != 3
            or coord_np.shape[-1] != 3
            or atype_np.shape != coord_np.shape[:2]
        ):
            raise ValueError(
                "rectangular coord and atype must match; packed coordinates require n_node"
            )
        nf, nloc = coord_np.shape[:2]
        counts = np.full(nf, nloc, dtype=np.int64)
    else:
        counts = _to_cpu_numpy(n_node)
        if (
            counts.ndim != 1
            or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
            or coord_np.shape != (sum(counts.tolist()), 3)
            or atype_np.shape != (coord_np.shape[0],)
        ):
            raise ValueError(
                "packed coord and atype must match the per-frame n_node counts"
            )
        counts = counts.astype(np.int64, copy=False)
        nf = len(counts)
    coord_np = coord_np.reshape(-1, 3)
    atype_np = atype_np.reshape(-1)
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    box_np = _to_cpu_numpy(box).reshape(nf, 3, 3) if box is not None else None

    centers, neighbors, shifts, frames = [], [], [], []
    for frame, (start, end) in enumerate(pairwise(offsets)):
        keep = np.flatnonzero(atype_np[start:end] >= 0)
        if not keep.size:
            continue
        cell = None if box_np is None else box_np[frame]
        i, j, image = search(coord_np[start:end][keep], cell)
        centers.append(keep[i])
        neighbors.append(keep[j])
        shifts.append(np.asarray(image, dtype=np.int64).reshape(-1, 3))
        frames.append(np.full(i.shape, frame, dtype=np.int64))
    i = np.concatenate(centers) if centers else np.empty(0, dtype=np.int64)
    j = np.concatenate(neighbors) if neighbors else np.empty(0, dtype=np.int64)
    image = np.concatenate(shifts) if shifts else np.empty((0, 3), dtype=np.int64)
    frame_id = np.concatenate(frames) if frames else np.empty(0, dtype=np.int64)
    return i, j, image, frame_id, counts
