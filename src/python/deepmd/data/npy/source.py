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

from deepmd.atomistic.frames import (
    InvalidFrameError,
    remap_atom_types,
)
from deepmd.data.reading.fields import (
    validate_atom_types,
    validate_stored_types,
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
            f"Invalid frame count or dtype in {path}: expected {nframes} frames, got "
            f"{values.dtype} with shape {values.shape}"
        )
    return values[rows]


class NpySource:
    """One system, with a single frame index across sorted set directories."""

    format = "npy"
    system_ids = None
    label_availability = None

    def __init__(self, path: Path, set_prefix: str = "set") -> None:
        self.path = path
        self.pbc = not (path / "nopbc").exists()
        names = path / "type_map.raw"
        self.type_map = tuple(names.read_text().split()) if names.exists() else None
        if self.type_map is not None:
            validate_stored_types(self.type_map, str(names))
        self._set_pattern = set_prefix + ".*"
        types = np.loadtxt(path / "type.raw", ndmin=1)
        if types.ndim != 1 or not types.size:
            raise ValueError(f"Expected a nonempty vector in {path / 'type.raw'}")
        self.slot_counts = len(types)
        validate_atom_types(
            types,
            str(path / "type.raw"),
            len(self.type_map) if self.type_map else None,
            dtype=np.int32,
        )
        self.types = types.astype(np.int32)
        self.types.setflags(write=False)
        self._paths: dict[tuple[int, tuple[str, ...]], Path | None] = {}
        self._type_maps: dict[
            tuple[tuple[str, ...] | None, tuple[str, ...] | None], np.ndarray
        ] = {}

    @property
    def ntypes(self) -> int:
        """Number of source types, including any named but unused species."""
        if self.type_map is not None:
            return len(self.type_map)
        return int(self.types.max()) + 1

    @cached_property
    def set_paths(self) -> tuple[Path, ...]:
        """Only sources passing a slot budget need to open their frame sets."""
        paths = tuple(
            sorted(p for p in self.path.glob(self._set_pattern) if p.is_dir())
        )
        if not paths:
            raise FileNotFoundError(
                f"No directories matching {self._set_pattern} in {self.path}"
            )
        return paths

    @cached_property
    def mixed(self) -> bool:
        mixed = [(d / "real_atom_types.npy").is_file() for d in self.set_paths]
        if any(mixed) and not all(mixed):
            raise ValueError(
                f"Every set in {self.path} must supply real_atom_types.npy"
            )
        return all(mixed)

    @cached_property
    def frame_offsets(self) -> np.ndarray:
        """Exclusive set boundaries in the original logical frame index."""
        counts = []
        for directory in self.set_paths:
            shape = np.load(directory / "coord.npy", mmap_mode="r").shape
            counts.append(shape[0] if len(shape) > 1 else 1)
        offsets = np.cumsum([0, *counts], dtype=np.int64)
        offsets.setflags(write=False)
        return offsets

    @cached_property
    def nframes(self) -> int:
        return int(self.frame_offsets[-1])

    def fixed_types(
        self,
        target: tuple[str, ...] | None,
        *,
        source: tuple[str, ...] | None = None,
    ) -> np.ndarray:
        """Map slots from the bound source order, defaulting to the file order."""
        if source is None:
            source = self.type_map
        key = (source, target)
        if key not in self._type_maps:
            types = remap_atom_types(self.types, source, target)
            types.setflags(write=False)
            self._type_maps[key] = types
        return self._type_maps[key]

    def column_path(self, index: int, candidates: tuple[str, ...]) -> Path | None:
        key = (index, candidates)
        if key not in self._paths:
            for name in candidates:
                path = self.set_paths[index] / f"{name}.npy"
                if path.is_file():
                    self._paths[key] = path
                    break
            else:
                self._paths[key] = None
        return self._paths[key]

    def _locate(
        self, indices: np.ndarray
    ) -> Iterator[tuple[int, slice | np.ndarray, np.ndarray]]:
        if len(self.set_paths) == 1:
            yield 0, slice(None), indices
            return
        set_ids = np.searchsorted(self.frame_offsets[1:], indices, side="right")
        for set_id in np.unique(set_ids):
            positions = np.flatnonzero(set_ids == set_id)
            yield set_id, positions, indices[positions] - self.frame_offsets[set_id]

    def read_sets(
        self,
        indices: np.ndarray,
        names: Mapping[str, tuple[str, ...]],
        load: Callable[[Path], np.ndarray],
        source_map: tuple[str, ...] | None,
        type_map: tuple[str, ...] | None,
    ) -> Iterator[tuple[slice | np.ndarray, dict[str, np.ndarray]]]:
        """Gather each requested column once per set, retaining every draw."""
        for index, positions, rows in self._locate(indices):
            start, stop = self.frame_offsets[index : index + 2]
            columns = {}
            for key, candidates in names.items():
                if key == "atype":
                    try:
                        columns[key] = self._read_types(
                            index, rows, load, source_map, type_map
                        )
                    except InvalidFrameError as error:
                        frame = start + rows[error.frame]
                        subject = "Mixed atom types" if self.mixed else "Atom types"
                        raise ValueError(
                            f"{subject} in {self.path}, frame {frame}: {error}"
                        ) from error
                    continue
                if key == "box" and not self.pbc:
                    continue
                path = self.column_path(index, candidates)
                if path is not None:
                    columns[key] = _read_column(path, stop - start, rows, load)
                elif key in ("coord", "box"):
                    raise FileNotFoundError(self.set_paths[index] / f"{key}.npy")
            yield positions, columns

    def _read_types(
        self,
        index: int,
        rows: np.ndarray,
        load: Callable[[Path], np.ndarray],
        source: tuple[str, ...] | None,
        target: tuple[str, ...] | None,
    ) -> np.ndarray:
        shape = (len(rows), self.slot_counts)
        if not self.mixed:
            return np.broadcast_to(self.fixed_types(target, source=source), shape)
        path = self.column_path(index, ("real_atom_types",))
        if path is None:
            raise FileNotFoundError(self.set_paths[index] / "real_atom_types.npy")
        start, stop = self.frame_offsets[index : index + 2]
        types = _read_column(path, stop - start, rows, load)
        if types.shape != shape:
            raise ValueError(
                f"Expected {self.slot_counts} real_atom_types per frame in {path}, "
                f"got {types.shape}"
            )
        return remap_atom_types(types, source, target)

    @cached_property
    def copy_counts(self) -> np.ndarray | None:
        """Training multiplicities in original frame order, absent if unspecified."""
        counts = None
        for i, directory in enumerate(self.set_paths):
            path = directory / "numb_copy.npy"
            if not path.is_file():
                continue
            start, stop = self.frame_offsets[i : i + 2]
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
        if counts is not None and len(counts):
            limit = np.iinfo(np.intp).max
            if counts.max() > limit // len(counts) and sum(map(int, counts)) > limit:
                raise ValueError(f"Total numb_copy is out of range in {self.path}")
            counts.setflags(write=False)
        return counts
