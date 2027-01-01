# SPDX-License-Identifier: LGPL-3.0-or-later
"""Index DeePMD NumPy systems by original frame, independently of set boundaries."""

from collections.abc import (
    Callable,
    Iterator,
    Mapping,
)
from functools import (
    cached_property,
)
from pathlib import (
    Path,
)

import numpy as np

from deepmd.structures import (
    InvalidFrameError,
    remap_atom_types,
)


def _read_column(
    path: Path,
    nframes: int,
    rows: np.ndarray,
    load: Callable[[Path], np.ndarray],
) -> np.ndarray:
    values = load(path)
    if values.ndim < 2 and values.size % nframes == 0:
        values = values.reshape(nframes, -1)
    elif nframes == 1 and values.shape[0] != 1:
        values = values[None]
    if (
        values.ndim == 0
        or values.shape[0] != nframes
        or values.dtype.kind not in "biuf"
    ):
        raise ValueError(
            f"Expected {nframes} numeric frames in {path}, got "
            f"{values.dtype} with shape {values.shape}"
        )
    return values[rows]


class NpySource:
    """One system, with a single frame index across sorted set directories."""

    format = "npy"
    system_ids = None
    label_availability = None

    def __init__(self, path: Path) -> None:
        self.path = path
        self.pbc = not (path / "nopbc").exists()
        names = path / "type_map.raw"
        self.type_map = tuple(names.read_text().split()) if names.exists() else None
        self._sets = tuple(sorted(p for p in path.glob("set.*") if p.is_dir()))
        if not self._sets:
            raise FileNotFoundError(f"No set.* directories in {path}")
        mixed = [(d / "real_atom_types.npy").is_file() for d in self._sets]
        if any(mixed) and not all(mixed):
            raise ValueError(f"Every set in {path} must supply real_atom_types.npy")
        self.mixed = all(mixed)
        types = np.loadtxt(path / "type.raw", ndmin=1)
        if types.ndim != 1 or not types.size:
            raise ValueError(f"Expected a nonempty vector in {path / 'type.raw'}")
        self.slot_counts = len(types)
        self._types = (
            None if self.mixed else remap_atom_types(types, self.type_map, None)
        )
        counts = []
        for directory in self._sets:
            shape = np.load(directory / "coord.npy", mmap_mode="r").shape
            counts.append(shape[0] if len(shape) > 1 else 1)
        self._offsets = np.cumsum([0, *counts])
        self.nframes = int(self._offsets[-1])
        self._paths: dict[tuple[int, tuple[str, ...]], Path | None] = {}
        self._type_maps: dict[tuple[str, ...] | None, np.ndarray] = {}

    def _column(self, index: int, candidates: tuple[str, ...]) -> Path | None:
        key = (index, candidates)
        if key not in self._paths:
            for name in candidates:
                path = self._sets[index] / f"{name}.npy"
                if path.is_file():
                    self._paths[key] = path
                    break
            else:
                self._paths[key] = None
        return self._paths[key]

    def _locate(
        self, indices: np.ndarray
    ) -> Iterator[tuple[int, slice | np.ndarray, np.ndarray]]:
        if len(self._sets) == 1:
            yield 0, slice(None), indices
            return
        set_ids = np.searchsorted(self._offsets[1:], indices, side="right")
        for set_id in np.unique(set_ids):
            positions = np.flatnonzero(set_ids == set_id)
            yield set_id, positions, indices[positions] - self._offsets[set_id]

    def read_sets(
        self,
        indices: np.ndarray,
        names: Mapping[str, tuple[str, ...]],
        load: Callable[[Path], np.ndarray],
        type_map: tuple[str, ...] | None,
    ) -> Iterator[tuple[slice | np.ndarray, dict[str, np.ndarray]]]:
        """Gather each requested column once per set, retaining every draw."""
        for index, positions, rows in self._locate(indices):
            start, stop = self._offsets[index : index + 2]
            columns = {}
            for key, candidates in names.items():
                if key == "atype":
                    try:
                        columns[key] = self._read_types(index, rows, load, type_map)
                    except InvalidFrameError as error:
                        frame = start + rows[error.frame]
                        raise ValueError(
                            f"{self.path}, frame {frame}, atom_types: {error}"
                        ) from error
                    continue
                if key == "box" and not self.pbc:
                    continue
                path = self._column(index, candidates)
                if path is not None:
                    columns[key] = _read_column(path, stop - start, rows, load)
                elif key in ("coord", "box"):
                    raise FileNotFoundError(self._sets[index] / f"{key}.npy")
            yield positions, columns

    def _read_types(
        self,
        index: int,
        rows: np.ndarray,
        load: Callable[[Path], np.ndarray],
        target: tuple[str, ...] | None,
    ) -> np.ndarray:
        shape = (len(rows), self.slot_counts)
        if self._types is not None:
            if target not in self._type_maps:
                self._type_maps[target] = remap_atom_types(
                    self._types, self.type_map, target
                )
            return np.broadcast_to(self._type_maps[target], shape)
        path = self._column(index, ("real_atom_types",))
        if path is None:
            raise FileNotFoundError(self._sets[index] / "real_atom_types.npy")
        start, stop = self._offsets[index : index + 2]
        types = _read_column(path, stop - start, rows, load)
        if types.shape != shape:
            raise ValueError(
                f"Expected {self.slot_counts} real_atom_types per frame in {path}, "
                f"got {types.shape}"
            )
        return remap_atom_types(types, self.type_map, target)

    @cached_property
    def copy_counts(self) -> np.ndarray | None:
        """Training multiplicities in original frame order, absent if unspecified."""
        counts = None
        for i, directory in enumerate(self._sets):
            path = directory / "numb_copy.npy"
            if not path.is_file():
                continue
            start, stop = self._offsets[i : i + 2]
            values = np.load(path)
            if (
                values.shape not in ((stop - start,), (stop - start, 1))
                or values.dtype.kind not in "iuf"
                or np.any(values < 0)
                or np.any(values >= 2**63)
                or not np.all(values == np.floor(values))
            ):
                raise ValueError(
                    f"Expected one nonnegative integer per frame in {path}"
                )
            if counts is None:
                counts = np.ones(self.nframes, dtype=np.int64)
            counts[start:stop] = values.ravel()
        return counts
