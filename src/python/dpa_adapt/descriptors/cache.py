# SPDX-License-Identifier: LGPL-3.0-or-later
"""Identity and publication of frame-level descriptor blocks."""

from __future__ import (
    annotations,
)

import hashlib
import json
import os
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.execution.runtime.cache import (
    BoundedCache,
)
from deepmd.files.publication import (
    staged_file_path,
)

if TYPE_CHECKING:
    from deepmd.atomistic.frames import (
        FrameRequirements,
    )
    from deepmd.data.reading.batch import (
        SampleBatch,
    )


@dataclass(frozen=True)
class DescriptorSpec:
    """Read declaration of a verified task, independent of the pooled features."""

    task: str | None
    type_map: tuple[str, ...]
    requirements: FrameRequirements
    width: int
    dtype: np.dtype


# Cache only source declarations. A fitted regressor owns any live session.
declarations: BoundedCache[tuple[str, str | None, tuple], DescriptorSpec] = (
    BoundedCache()
)


def descriptor_path(batch: SampleBatch, definition: dict[str, Any]) -> Path:
    """Identify original rows, geometry and only the active descriptor inputs."""
    digest = hashlib.sha256(json.dumps(definition, sort_keys=True).encode())

    def add(values: np.ndarray | None) -> None:
        if values is None:
            digest.update(b"missing")
            return
        array = np.ascontiguousarray(values)
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array)

    frames = batch.frames
    assert frames is not None
    digest.update(json.dumps(frames.type_map).encode())
    add(np.asarray(batch.selection.frame_indices))
    add(frames.positions)
    add(frames.atom_types)
    add(frames.slot_offsets)
    add(batch.source_slot_counts)
    add(frames.cell)
    add(np.asarray(frames.pbc))
    for name, column in sorted((frames.conditions or {}).items()):
        if column is None:
            continue
        digest.update(name.encode())
        add(column.values)
        add(column.frame_present)
        add(column.row_present)
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "dpa_adapt" / "desc_cache" / f"{digest.hexdigest()}.npy"


def read_descriptors(
    path: Path, shape: tuple[int, int], dtype: np.dtype, *, mapped: bool
) -> np.ndarray | None:
    """Reject malformed arrays before supplying any row to a regressor."""
    try:
        values = np.load(path, mmap_mode="r" if mapped else None, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if (
        not isinstance(values, np.ndarray)
        or values.shape != shape
        or values.dtype != dtype
    ):
        return None
    return values if np.isfinite(values).all() else None


def save_descriptors(path: Path, features: np.ndarray) -> None:
    """Publish only complete feature blocks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with staged_file_path(path) as staged:
        np.save(staged, features)
