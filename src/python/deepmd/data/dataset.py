# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read selected rows from a collection of indexed DeePMD sources."""

from __future__ import (
    annotations,
)

from contextlib import (
    AbstractContextManager,
)
from functools import (
    lru_cache,
    partial,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.data.npy import (
    NpySource,
)
from deepmd.data.paths import (
    is_lmdb,
    process_systems,
    read_system_list,
)
from deepmd.files import (
    file_identity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
        Sequence,
    )
    from types import (
        TracebackType,
    )

    from deepmd.data.batch import (
        FrameSelection,
        SampleBatch,
    )
    from deepmd.quantities import (
        QuantitySpec,
    )
    from deepmd.structures import (
        FrameRequirements,
    )


def open_dataset(
    systems: str | Path | Sequence[str | Path],
    *,
    base: str | Path = ".",
    rglob_patterns: list[str] | None = None,
) -> Dataset:
    """Open NPY systems in source occurrence order.

    Relative paths, including paths listed in a text file, refer to the launch
    directory. Repeated entries retain distinct indices and share file handles.
    Close the dataset after the last read or use it as a context manager.
    """
    base = Path(base).absolute()
    if isinstance(systems, (str, Path)):
        path = base / systems
        if path.is_file() and not is_lmdb(str(path)):
            if path.suffix.lower() in (".h5", ".hdf5"):
                raise ValueError(f"Expected an NPY dataset, got {path}")
            systems = read_system_list(str(path))
        else:
            systems = [systems]
    paths = []
    for system in systems:
        root = base / system
        if not root.is_dir() and not is_lmdb(str(root)):
            raise ValueError(f"Expected an NPY dataset, got {root}")
        paths.extend(process_systems(str(root), patterns=rglob_patterns))
    if not paths:
        raise ValueError(f"No NPY sources in {systems!r}")
    for path in paths:
        if is_lmdb(path):
            raise ValueError(f"Expected an NPY dataset, got {path}")
    return Dataset(tuple(Path(p) for p in paths))


class Dataset(AbstractContextManager):
    """Source metadata and shared resources for independent readers."""

    def __init__(self, paths: tuple[Path, ...]) -> None:
        self.paths = paths
        self._closed = False
        self._load = lru_cache(maxsize=128)(partial(np.load, mmap_mode="r"))
        sources = {}
        index = []
        for path in paths:
            identity = file_identity(path)
            if identity not in sources:
                sources[identity] = NpySource(path)
            index.append(sources[identity])
        self.index = tuple(index)

    def close(self) -> None:
        """Release file handles. Previously delivered batches remain usable."""
        self._load.cache_clear()
        self._closed = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _groups(
        self, selection: FrameSelection
    ) -> Iterator[tuple[NpySource, np.ndarray, np.ndarray]]:
        if self._closed:
            raise RuntimeError("Cannot read a closed dataset")
        sources = selection.source_index
        indices = np.asarray(selection.frame_indices)
        for index in (sources,) if isinstance(sources, int) else np.unique(sources):
            if index >= len(self.index):
                raise IndexError(f"Source index {index} outside [0, {len(self.index)})")
            source = self.index[index]
            rows = (
                np.arange(len(indices), dtype=np.int64)
                if isinstance(sources, int)
                else np.flatnonzero(sources == index)
            )
            frames = indices if isinstance(sources, int) else indices[rows]
            if (frames >= source.nframes).any():
                raise IndexError(
                    f"Frame {frames.max()} outside [0, {source.nframes}) in {source.path}"
                )
            yield source, rows, frames

    def slot_counts(self, selection: FrameSelection) -> np.ndarray:
        """Return the original slot count of every draw, including vacancies."""
        counts = np.empty(len(selection), dtype=np.int64)
        for source, rows, _ in self._groups(selection):
            counts[rows] = source.slot_counts
        return counts

    def reader(
        self,
        *,
        type_map: Sequence[str] | None = None,
        frames: FrameRequirements | None = None,
        columns: Mapping[str, QuantitySpec] | None = None,
        selected_types: Mapping[str, Sequence[int]] | None = None,
    ) -> Callable[[FrameSelection], SampleBatch]:
        """Bind the model type order, conditions and requested reference columns.

        With no frame requirements the reader returns only the named columns.
        Column names refer to stored quantities. For compact atomic labels,
        selected_types supplies their element indices in the target type map.
        The returned reader accepts a selection and an optional subset of
        columns. Resolving aliases before subsetting preserves literal names.
        """
        from deepmd.data.columns import (
            assemble,
            column_names,
        )

        target = tuple(type_map) if type_map is not None else None
        references = dict(columns or {})
        conditions = dict(frames.conditions) if frames is not None else {}
        for name in references.keys() & conditions.keys():
            if references[name] != conditions[name]:
                raise ValueError(f"Incompatible definitions of column {name!r}")
        declared = conditions | references
        bound = column_names(declared, frames is not None)

        def read(
            selection: FrameSelection, *, columns: Sequence[str] | None = None
        ) -> SampleBatch:
            """Read all bound columns or a subset with the same storage names."""
            if columns is None:
                requested, specs, names = references, declared, bound
            else:
                requested = {key: references[key] for key in columns}
                specs = conditions | requested
                names = {
                    key: bound[key] for key in column_names(specs, frames is not None)
                }

            if not len(selection):
                raise ValueError("A batch must contain at least one frame")
            groups = []
            result_map = target
            for source, rows, indices in self._groups(selection):
                if "atype" in names and target is None:
                    if groups and result_map != source.type_map:
                        raise ValueError(
                            "Mixed element tables require a target type_map"
                        )
                    result_map = source.type_map
                    if result_map is None and source.mixed:
                        raise ValueError(f"Missing type_map for {source.path}")
                for positions, data in source.read_sets(
                    indices, names, self._load, target
                ):
                    groups.append((rows[positions], data, source.path))
            return assemble(
                selection,
                groups,
                result_map,
                frames,
                requested,
                specs,
                selected_types or {},
            )

        return read
