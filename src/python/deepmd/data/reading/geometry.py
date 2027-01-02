# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded geometry reads with source frame identities."""

from __future__ import (
    annotations,
)

import logging
from itertools import (
    islice,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np

from deepmd.atomistic.frames import (
    FrameRequirements,
)
from deepmd.data.reading.batch import (
    FrameSelection,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.data.lmdb.fields import (
        LmdbDecodeConfig,
    )
    from deepmd.data.lmdb.source import (
        LmdbSource,
    )
    from deepmd.data.reading.dataset import (
        Dataset,
    )

log = logging.getLogger(__name__)


class GeometryWindow(NamedTuple):
    """Host geometries in Å with original slot order and source frame indices."""

    coord: np.ndarray
    types: np.ndarray
    cell: np.ndarray | None
    path: str
    rows: np.ndarray
    frame_key: Callable[[int], bytes] | None = None

    def select(self, indices: slice | np.ndarray) -> GeometryWindow:
        """Keep row identities aligned through filtering and batching."""
        return self._replace(
            coord=self.coord[indices],
            types=self.types[indices],
            cell=None if self.cell is None else self.cell[indices],
            rows=self.rows[indices],
        )

    def location(self, index: int) -> str:
        """Locate a window row in the original source."""
        row = int(self.rows[index])
        location = f"{self.path}, frame {row}"
        if self.frame_key is not None:
            location += f" (key {self.frame_key(row).decode()})"
        return location


def npy_windows(
    dataset: Dataset,
    index: int,
    type_map: tuple[str, ...] | None,
    *,
    copies: np.ndarray | None = None,
) -> Iterator[GeometryWindow]:
    """Read original NPY rows once per set, skipping unrequested rows before I/O."""
    source = dataset.index[index]
    read = dataset.reader(type_map=type_map, frames=FrameRequirements())
    window_size = 128
    for part, path in enumerate(source.set_paths):
        begin, end = source.frame_offsets[part : part + 2]
        for start in range(begin, end, window_size):
            rows = np.arange(start, min(start + window_size, end), dtype=np.int64)
            if copies is not None:
                rows = rows[copies[rows] > 0]
            if not rows.size:
                continue
            frames = read(FrameSelection(index, rows)).frames
            yield GeometryWindow(
                frames.positions.reshape(len(rows), -1),
                frames.atom_types,
                frames.cell.reshape(len(rows), 9) if source.pbc else None,
                str(dataset.paths[index] / path.name),
                rows,
            )


def lmdb_windows(
    source: LmdbSource,
    decoder: LmdbDecodeConfig,
    *,
    keys: np.ndarray | None = None,
    accept: Callable[[dict[str, np.ndarray]], bool] | None = None,
    max_frames: int = 2000,
) -> Iterator[GeometryWindow]:
    """Sample without replacement, grouping retained keys by stored slot count.

    A fixed permutation gives the same sample at each cutoff. Only accepted
    frames consume the budget. Width metadata is unnecessary for sampling.
    """
    count = source.nframes if keys is None else len(keys)
    if count > max_frames:
        keys = np.random.RandomState(42).permutation(count if keys is None else keys)
    records = source.geometries(range(count) if keys is None else keys, decoder)
    if accept is not None:
        records = ((key, frame) for key, frame in records if accept(frame))
    sampled = sorted(islice(records, max_frames))
    if count > max_frames:
        log.info(
            "LMDB neighbor survey of %s sampled %d frames without replacement "
            "from %d size-selected frames. Extrema refer to this sample.",
            source.path,
            len(sampled),
            count,
        )
    groups: dict[int, list[tuple[int, dict[str, np.ndarray]]]] = {}
    for key, frame in sampled:
        groups.setdefault(len(frame["atype"]), []).append((key, frame))
    for width, group in groups.items():
        yield GeometryWindow(
            np.stack([f["coord"].reshape(width * 3) for _, f in group]),
            np.stack([f["atype"].reshape(width) for _, f in group]),
            np.stack([f["box"].reshape(9) for _, f in group]) if source.pbc else None,
            str(source.path),
            np.asarray([key for key, _ in group], dtype=np.int64),
            source.index.frame_key,
        )
