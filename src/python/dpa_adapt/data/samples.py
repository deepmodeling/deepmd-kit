# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind physical frame sources and requested regression columns in input order."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
    nullcontext,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ObservedValues,
    QuantitySpec,
)
from deepmd.files.identity import (
    FileIdentity,
    file_identity,
)
from dpa_adapt.data.labels import (
    metadata,
)
from dpa_adapt.data.systems import (
    _column_batches,
    _column_source,
    _DataInput,
    _get_source,
    _set_directories,
    _system_sets,
    load_data,
    resolve_system_paths,
    system_inputs,
)
from dpa_adapt.data.type_map import (
    data_type_map,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    import dpdata

    from deepmd.atomistic.frames import (
        FrameRequirements,
    )
    from deepmd.data.npy.source import (
        NpySource,
    )
    from deepmd.data.reading.batch import (
        SampleBatch,
    )
    from deepmd.data.reading.dataset import (
        Dataset,
    )


@dataclass(frozen=True)
class Source:
    """A single occurrence of a dataset source or an in-memory system."""

    index: int
    path: Path | None
    count: int
    system: dpdata.System | None = None
    npy: NpySource | None = None
    dataset_index: int | None = None

    def frame_blocks(self) -> Iterator[tuple[object, slice]]:
        """Identify physical row ranges in the original files and set order."""
        if self.npy is not None:
            sets = zip(self.npy.set_paths, np.diff(self.npy.frame_offsets), strict=True)
        elif self.system is not None and (stored := _system_sets(self.system)):
            sets = ((folder, size) for folder, size in stored)
        else:
            # Dataset assigns one path to every occurrence of an LMDB file.
            yield self.path if self.path is not None else self.system, slice(None)
            return

        start = 0
        for folder, size in sets:
            stop = start + size
            yield file_identity(folder / "coord.npy"), slice(start, stop)
            start = stop

    @cached_property
    def info(self) -> dict[str, Any]:
        return metadata(self.path) if self.path is not None else {}


@contextmanager
def open_sources(
    data: _DataInput | Dataset, fmt: str | None = None
) -> Iterator[tuple[list[Source], Dataset | None]]:
    """Open formal NPY and LMDB inputs without decoding unrelated columns."""
    from deepmd.data import (
        open_dataset,
    )
    from deepmd.data.reading.dataset import (
        Dataset,
    )
    from deepmd.data.reading.paths import (
        process_systems,
    )

    inputs = data if isinstance(data, list) else [data]
    if not inputs:
        raise ValueError("At least one system is required.")
    if isinstance(data, Dataset):
        opened = nullcontext(data)
        order = range(len(data.paths))
    elif fmt in (None, "deepmd/npy", "deepmd/comp", "lmdb") and all(
        isinstance(item, (str, Path)) for item in inputs
    ):
        paths = resolve_system_paths(inputs, "data")
        opened = open_dataset(paths[0] if len(paths) == 1 else paths, base=Path.cwd())
        order = range(len(opened.paths))
    else:
        # A single reader owns every disk occurrence, including repeated LMDB
        # files. Its indices exclude the systems supplied directly in memory.
        order = []
        paths = []
        for item in inputs:
            if isinstance(item, (str, Path)) and fmt in (
                None,
                "deepmd/npy",
                "deepmd/comp",
                "lmdb",
            ):
                roots = resolve_system_paths([item], "data")
                expanded = process_systems([str(root.absolute()) for root in roots])
                if not expanded:
                    raise ValueError(f"No NPY or LMDB sources in {item!r}")
                order.extend(range(len(paths), len(paths) + len(expanded)))
                paths.extend(map(Path, expanded))
            else:
                order.extend(load_data(item, fmt=fmt))
        opened = Dataset(tuple(paths)) if paths else nullcontext(None)

    with opened as dataset:
        sources = []
        for i, entry in enumerate(order):
            if isinstance(entry, int):
                src = dataset.index[entry]
                npy = src if src.format == "npy" else None
                sources.append(
                    Source(
                        i,
                        dataset.paths[entry],
                        src.nframes,
                        npy=npy,
                        dataset_index=entry,
                    )
                )
            else:
                origin = _get_source(entry)
                path = Path(origin) if origin else None
                sources.append(Source(i, path, len(entry), entry))
        yield sources, dataset


def check_condition_sources(
    sources: Sequence[Source | Path],
    targets: tuple[str, ...],
    conditions: set[str],
    labels: np.ndarray | None = None,
) -> None:
    """Reject label and condition columns referring to the same physical input."""
    if not conditions or (not targets and labels is None):
        return

    def origins(
        keys: set[str] | tuple[str, ...], supplied: np.ndarray | None = None
    ) -> tuple[dict[FileIdentity, Path], list[np.ndarray]]:
        files = {}
        arrays = [] if supplied is None else [supplied]
        columns: dict[Path, set[str]] = {}
        for src in sources:
            if isinstance(src, Path):
                columns.setdefault(src, set()).update(keys)
                continue
            for key in keys:
                stored = key
                if src.system is not None:
                    stored, values = _column_source(src.system, key)
                    if values is not None:
                        arrays.append(values)
                if src.path is not None:
                    columns.setdefault(src.path, set()).add(stored)
        for root, stored_keys in columns.items():
            for folder in _set_directories(root):
                for key in stored_keys:
                    path = folder / f"{key}.npy"
                    if path.is_file():
                        files[file_identity(path)] = path
        # A slice of a memory-mapped column still carries its source identity.
        for array in arrays:
            while isinstance(array, np.ndarray):
                if isinstance(array, np.memmap) and array.filename:
                    files[file_identity(array.filename)] = Path(array.filename)
                    break
                array = array.base
        return files, arrays

    inputs, context = origins(conditions)
    outputs, references = origins(targets, labels)
    for identity in inputs.keys() & outputs.keys():
        raise ValueError(
            f"Target {outputs[identity]} aliases condition {inputs[identity]}."
        )
    if any(np.shares_memory(ref, x) for ref in references for x in context):
        raise ValueError("A target aliases an input condition.")


@dataclass
class _SelectedFrames:
    """Read budget for a subset of an indexed NPY or LMDB source."""

    path: Path | str
    nframes: int
    slot_counts: int | np.ndarray | None


def source_batches(
    source: Source,
    dataset: Dataset | None,
    requirements: FrameRequirements,
    type_map: tuple[str, ...],
    unnamed_types: tuple[str, ...] | None,
    columns: dict[str, QuantitySpec],
    *,
    include: np.ndarray | None = None,
) -> Iterator[SampleBatch]:
    """Read the requested conditions and references in the same physical window."""
    from deepmd.data.reading.batch import (
        FrameSelection,
        SampleBatch,
    )
    from deepmd.data.reading.windows import (
        windows,
    )

    if include is not None and include.all():
        include = None
    if source.dataset_index is not None:
        assert dataset is not None
        src = dataset.index[source.dataset_index]
        order = type_map if src.type_map else unnamed_types or type_map
        read = dataset.reader(type_map=order, frames=requirements, columns=columns)

        # Partition before reading any inputs. Excluded test frames do not
        # supply conditions, labels or the slot budget of a validation window.
        index = src
        selected = None
        if include is not None:
            selected = np.flatnonzero(include)
            widths = src.slot_counts
            if isinstance(widths, np.ndarray):
                widths = widths[selected]
            index = _SelectedFrames(src.path, len(selected), widths)

        def read_window(selection: FrameSelection) -> SampleBatch:
            rows = selection.frame_indices
            if selected is not None:
                rows = selected[rows]
            return read(FrameSelection(source.dataset_index, rows))

        yield from windows([index], read_window)
        return

    # dpdata objects may have been edited in memory. Their original paths
    # supply only fields that the object does not carry itself.
    system = source.system
    assert system is not None
    coords, boxes, types = system_inputs(system)
    types = np.broadcast_to(types, system.data["coords"].shape[:2])
    order = tuple(data_type_map(system)) or unnamed_types or type_map
    requested = set(requirements.conditions) | set(columns) | {"frame_mask"}
    for span, arrays in _column_batches(system, requested, include):
        rows = range(span.start, span.stop) if isinstance(span, slice) else span
        n = len(rows)
        mask = arrays.pop("frame_mask", None)
        if mask is not None and (mask.size != n or not np.isin(mask, (0, 1)).all()):
            raise ValueError("Expected a frame_mask of zero or one per frame.")
        conditions = {
            key: ObservedValues(arrays[key])
            for key in requirements.conditions
            if key in arrays
        }
        frames = AtomicFrames(
            coords[span].reshape(n, -1, 3),
            types[span],
            type_map=order,
            pbc=boxes is not None,
            cell=None if boxes is None else boxes[span].reshape(n, 3, 3),
            conditions=conditions,
        )
        observed = {
            name: ObservedValues(arrays[name]) if name in arrays else None
            for name in columns
        }
        yield SampleBatch(
            FrameSelection(source.index, rows),
            frames,
            observed,
            True if mask is None else mask.reshape(n).astype(bool),
        )
