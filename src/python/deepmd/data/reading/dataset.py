# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read selected rows from a collection of indexed DeePMD sources."""

from __future__ import (
    annotations,
)

from contextlib import (
    AbstractContextManager,
    ExitStack,
)
from dataclasses import (
    dataclass,
    replace,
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

from deepmd.atomistic.frames import (
    InvalidFrameError,
    remap_atom_types,
)
from deepmd.data.npy.source import (
    NpySource,
)
from deepmd.data.reading.paths import (
    is_lmdb,
    process_systems,
    read_system_list,
)
from deepmd.files.identity import (
    file_identity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )
    from types import (
        TracebackType,
    )

    from deepmd.atomistic.frames import (
        FrameRequirements,
    )
    from deepmd.atomistic.quantities import (
        QuantitySpec,
    )
    from deepmd.data.lmdb import (
        LmdbSource,
    )
    from deepmd.data.reading.batch import (
        FrameSelection,
        SampleBatch,
    )


def open_dataset(
    systems: str | Path | Sequence[str | Path],
    *,
    base: str | Path = ".",
    rglob_patterns: list[str] | None = None,
) -> Dataset:
    """Open NPY systems and LMDB databases in source occurrence order.

    Relative paths, including paths listed in a text file, refer to the launch
    directory. Repeated entries retain distinct indices and share file handles.
    Close the dataset after the last read or use it as a context manager.
    """
    base = Path(base).absolute()
    if isinstance(systems, (str, Path)):
        path = base / systems
        if path.is_file() and not is_lmdb(str(path)):
            if path.suffix.lower() in (".h5", ".hdf5"):
                raise ValueError(f"Expected an NPY or LMDB dataset, got {path}")
            systems = read_system_list(str(path), base=base)
        else:
            systems = [systems]
    paths = []
    for system in systems:
        root = base / system
        if not root.is_dir() and not is_lmdb(str(root)):
            raise ValueError(f"Expected an NPY or LMDB dataset, got {root}")
        paths.extend(process_systems(str(root), patterns=rglob_patterns))
    if not paths:
        raise ValueError(f"No NPY or LMDB sources in {systems!r}")
    return Dataset(tuple(Path(p) for p in paths))


class Dataset(AbstractContextManager):
    """Source metadata and shared resources for independent readers."""

    def __init__(self, paths: tuple[Path, ...], *, set_prefix: str = "set") -> None:
        self.paths = paths
        self._closed = False
        self._load = lru_cache(maxsize=128)(partial(np.load, mmap_mode="r"))
        sources = {}
        index = []
        with ExitStack() as resources:
            for path in paths:
                database = is_lmdb(str(path))
                identity = file_identity(path / "data.mdb" if database else path)
                if identity not in sources:
                    if database:
                        from deepmd.data.lmdb import (
                            LmdbSource,
                        )

                        source = LmdbSource(path)
                        resources.callback(source.close)
                    else:
                        source = NpySource(path, set_prefix=set_prefix)
                    sources[identity] = source
                index.append(sources[identity])
            self.index = tuple(index)
            self._resources = resources.pop_all()

    def close(self) -> None:
        """Release file handles. Previously delivered batches remain usable."""
        self._load.cache_clear()
        self._resources.close()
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
    ) -> Iterator[tuple[NpySource | LmdbSource, np.ndarray, np.ndarray]]:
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
        for source, rows, indices in self._groups(selection):
            sizes = source.slot_counts
            if sizes is None:
                keys, inverse = np.unique(indices, return_inverse=True)
                counts[rows] = source.read_slot_counts(keys)[inverse]
            elif isinstance(sizes, int):
                counts[rows] = sizes
            else:
                counts[rows] = sizes[indices]
        return counts

    def reader(
        self,
        *,
        type_map: Sequence[str] | None = None,
        source_type_map: Sequence[str] | None = None,
        frames: FrameRequirements | None = None,
        columns: Mapping[str, QuantitySpec] | None = None,
        selected_types: Mapping[str, Sequence[int]] | None = None,
    ) -> BatchReader:
        """Bind the model type order, conditions and requested reference columns.

        Parameters
        ----------
        type_map : sequence of str, optional
            Target element order. Defaults to the source order.
        source_type_map : sequence of str, optional
            Element order of the data task for sources without stored names.
            Without either declaration, source indices follow the target order.
        frames : FrameRequirements, optional
            Geometry and conditions to include. Omit to read only columns.
        columns : mapping of str to QuantitySpec, optional
            Complete declaration of stored quantities. Aliases resolve before
            subsetting so that literal names retain their meaning.
        selected_types : mapping of str to sequence of int, optional
            Elements of each compact atomic label in target numbering.
            Full slot arrays retain every row regardless of this selection.

        Returns
        -------
        BatchReader
            Reader accepting a frame selection and an optional column subset.
        """
        from deepmd.data.reading.columns import (
            column_names,
        )

        target = tuple(type_map) if type_map is not None else None
        source = tuple(source_type_map) if source_type_map is not None else None
        references = dict(columns or {})
        conditions = dict(frames.conditions) if frames is not None else {}
        for name in references.keys() & conditions.keys():
            if references[name] != conditions[name]:
                raise ValueError(f"Incompatible definitions of column {name!r}")
        declared = conditions | references
        bound = column_names(declared, frames is not None)
        if frames is not None and frames.precision:
            real = {"positions", "cell"}
            real.update(
                key for key, spec in declared.items() if spec.value_kind == "real"
            )
            if invalid := frames.precision.keys() - real:
                raise ValueError(
                    f"Expected precision for {sorted(real)}, got unknown or "
                    f"non-floating fields {sorted(invalid)}"
                )

        return BatchReader(
            dataset=self,
            target=target,
            source_type_map=source,
            frames=frames,
            references=references,
            specs=declared,
            names=bound,
            selected_types=selected_types or {},
        )


@dataclass(frozen=True)
class BatchReader:
    """A column binding shared by selected reads and bounded source scans."""

    dataset: Dataset
    target: tuple[str, ...] | None
    source_type_map: tuple[str, ...] | None
    frames: FrameRequirements | None
    references: Mapping[str, QuantitySpec]
    specs: Mapping[str, QuantitySpec]
    names: Mapping[str, tuple[str, ...]]
    selected_types: Mapping[str, Sequence[int]]

    def subset(self, columns: Sequence[str]) -> BatchReader:
        """Retain bound aliases and all frame conditions when selecting references."""
        from deepmd.data.reading.columns import (
            column_names,
        )

        references = {key: self.references[key] for key in columns}
        conditions = self.frames.conditions if self.frames is not None else {}
        specs = {**conditions, **references}
        keys = column_names(specs, self.frames is not None)
        return replace(
            self,
            references=references,
            specs=specs,
            names={key: self.names[key] for key in keys},
        )

    def __call__(
        self, selection: FrameSelection, *, columns: Sequence[str] | None = None
    ) -> SampleBatch:
        """Read all selected rows, optionally restricting the bound references."""
        reader = self if columns is None else self.subset(columns)
        return reader.assemble(selection)

    def assemble(
        self,
        selection: FrameSelection,
        records: dict[int, dict[str, np.ndarray | float | int]] | None = None,
    ) -> SampleBatch:
        """Assemble rows, reusing records decoded while sizing a single LMDB window."""
        from deepmd.data.reading.columns import (
            assemble,
        )

        if not len(selection):
            raise ValueError("A batch must contain at least one frame")
        groups = []
        result_map = self.target
        for source, rows, indices in self.dataset._groups(selection):
            source_map = source.type_map or self.source_type_map
            if "atype" in self.names and self.target is None:
                if groups and result_map != source_map:
                    raise ValueError("Mixed element tables require a target type_map")
                result_map = source_map
                if result_map is None and (
                    source.mixed
                    if isinstance(source, NpySource)
                    else source.ntypes is None
                ):
                    raise ValueError(f"Missing type_map for {source.path}")
            if isinstance(source, NpySource):
                blocks = source.read_sets(
                    indices, self.names, self.dataset._load, source_map, self.target
                )
            else:
                blocks = _read_records(
                    source,
                    indices,
                    self.names,
                    source_map,
                    self.target,
                    self.specs,
                    records,
                )
            for positions, data in blocks:
                groups.append((rows[positions], data, source))
        return assemble(
            selection,
            groups,
            result_map,
            self.frames,
            self.references,
            self.specs,
            self.selected_types,
        )


def _read_records(
    source: LmdbSource,
    indices: np.ndarray,
    names: Mapping[str, tuple[str, ...]],
    source_map: tuple[str, ...] | None,
    type_map: tuple[str, ...] | None,
    specs: Mapping[str, QuantitySpec],
    records: dict[int, dict[str, np.ndarray | float | int]] | None,
) -> Iterator[tuple[slice | list[int], dict[str, np.ndarray]]]:
    """Decode each key once, gathering compatible columns in request order."""
    if records is None:
        keys = dict.fromkeys(indices)
        records = dict(zip(keys, source.read_records(keys, names), strict=True))
    if "hessian" in specs and specs["hessian"].axes.count("atom") == 2:
        # A matrix can be the entire read window. Preserve the individual
        # views instead of allocating a second, stacked set of matrices.
        by_shape = ([row] for row in range(len(indices)))
    elif len(records) == 1:
        by_shape = [range(len(indices))]
    else:
        groups = {}
        for row, index in enumerate(indices):
            record = records[index]
            signature = tuple(
                (name, value.shape, value.dtype)
                if isinstance(value, np.ndarray)
                else (name, type(value))
                for name, value in record.items()
            )
            groups.setdefault(signature, []).append(row)
        by_shape = groups.values()

    for rows in by_shape:
        first = records[indices[rows[0]]]
        if len(rows) == 1:
            data = {key: np.asarray(value)[None] for key, value in first.items()}
        else:
            frames = [records[indices[row]] for row in rows]
            data = {key: np.asarray([frame[key] for frame in frames]) for key in first}
        if "atype" in data:
            try:
                data["atype"] = remap_atom_types(data["atype"], source_map, type_map)
            except InvalidFrameError as error:
                frame = indices[rows[error.frame]]
                raise ValueError(
                    f"{source.path}, frame {frame}, atom_types: {error}"
                ) from error
        yield slice(None) if len(rows) == len(indices) else rows, data
