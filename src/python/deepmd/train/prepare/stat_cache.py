# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scoped access to persistent training-statistics caches."""

from __future__ import (
    annotations,
)

import hashlib
import json
from collections.abc import (
    Mapping,
)
from contextlib import (
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

import numpy as np

from deepmd.files.arrays import (
    DPH5Path,
    DPOSPath,
    DPPath,
)
from deepmd.files.identity import (
    FileIdentity,
    file_identity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    import h5py

    from deepmd.train.session.input import (
        TrainingTaskConfig,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )

StatFileMode = Literal["read", "update"]

_HDF5_SUFFIXES = {".h5", ".hdf5"}
_PAIR_TRANSACTION_MARKER = "__deepmd_output_stat_transaction__"
_INPUT_TRANSACTION_MARKER = "__deepmd_input_stat_transaction__"


@dataclass(frozen=True)
class StatFileSpec:
    """Describe a statistics cache without opening it.

    Parameters
    ----------
    path
        Cache path. ``None`` disables persistent statistics storage.
    mode
        ``read`` opens an existing cache read-only. ``update`` creates the
        cache when necessary and permits statistics writers to update it.

    Raises
    ------
    ValueError
        If the mode is invalid, the path is empty, or read mode has no path.
    """

    path: str | None
    mode: StatFileMode = "update"

    @property
    def target(self) -> Path | None:
        """Resolve the cache location for both conflict checks and I/O."""
        return Path(self.path).expanduser().resolve() if self.path is not None else None

    def __post_init__(self) -> None:
        if self.mode not in ("read", "update"):
            raise ValueError(
                "`stat_file_mode` must be either 'read' or 'update', "
                f"but received {self.mode!r}."
            )
        if self.path is not None and not isinstance(self.path, str):
            raise ValueError(f"`stat_file` must be a path string, got {self.path!r}.")
        if self.path is not None and not self.path.strip():
            raise ValueError("`stat_file` must not be empty.")
        if self.path is None and self.mode == "read":
            raise ValueError("`stat_file_mode='read'` requires `stat_file`.")


def stat_file_specs_by_task(
    spec: StatFileSpec | Mapping[str, StatFileSpec] | None,
    task_names: Sequence[str],
) -> dict[str, StatFileSpec]:
    """Normalize statistics-cache configuration by task.

    Parameters
    ----------
    spec
        One single-task specification, a mapping for multi-task training, or
        ``None`` when persistent caching is disabled.
    task_names
        Ordered task names owned by the trainer.

    Returns
    -------
    dict[str, StatFileSpec]
        One validated specification per task.

    Raises
    ------
    TypeError
        If a single specification is supplied for multiple tasks.
    KeyError
        If a task is absent from a supplied mapping.
    ValueError
        If multiple tasks reference the same physical cache path.
    """
    if spec is None:
        specs = {task: StatFileSpec(None) for task in task_names}
    elif isinstance(spec, Mapping):
        specs = {task: spec[task] for task in task_names}
    else:
        if len(task_names) != 1:
            raise TypeError(
                "Multi-task training requires one statistics-cache "
                "configuration per task."
            )
        specs = {task_names[0]: spec}

    owners: dict[FileIdentity, str] = {}
    for task, task_spec in specs.items():
        path = task_spec.target
        if path is None:
            continue
        identity = file_identity(path)
        if identity in owners:
            raise ValueError(
                "Each training task must use a distinct statistics-cache path. "
                f"{task!r} and {owners[identity]!r} both use {str(path)!r}."
            )
        owners[identity] = task
    return specs


@contextmanager
def open_stat_file(
    spec: StatFileSpec,
) -> Iterator[_StatCache | None]:
    """Open one statistics cache for a bounded initialization scope.

    Existing HDF5 caches in update mode remain read-only until the first
    write. A cache hit therefore neither acquires a writer lock nor changes
    the file's HDF5 write-status metadata.

    Parameters
    ----------
    spec
        Statistics-cache configuration.

    Yields
    ------
    DPPath or None
        Scoped cache root, or ``None`` when persistent storage is disabled.

    Raises
    ------
    FileNotFoundError
        If read mode targets a cache that does not exist.
    ValueError
        If the target has an unsupported type.
    """
    target = spec.target
    if target is None:
        yield None
        return

    if not target.exists() and spec.mode == "read":
        raise FileNotFoundError(
            f"Statistics cache {str(target)!r} does not exist in read mode."
        )

    if target.is_dir() or (
        not target.exists() and target.suffix.lower() not in _HDF5_SUFFIXES
    ):
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
        root = DirectoryCache(target, mode="r" if spec.mode == "read" else "a")
        yield root
        return

    if target.exists() and not target.is_file():
        raise ValueError(
            f"Statistics cache {str(target)!r} is neither a file nor a directory."
        )
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)

    owner = _H5StatFile(target, spec.mode)
    try:
        yield _H5StatPath(owner, "/")
    finally:
        owner.close()


def sample_cache(
    root: _StatCache | None, task: TrainingTask, config: TrainingTaskConfig
) -> _StatCache | None:
    """Scope all statistics to one ordered sample without reading frame values."""
    from deepmd.data.reading.paths import (
        source_snapshot,
    )
    from deepmd.dpmodel.definition.constraints import (
        DEFAULT_STAT_NBATCH,
    )
    from deepmd.train.sampling.plan.group import (
        iter_data_sources,
    )

    if root is None:
        return None
    sources = list(iter_data_sources(task.training_data))
    paths = [path for source in sources for path in source.iter_source_paths()]
    # The file snapshot is order independent. Retain the ordered occurrences
    # separately so repeating or moving a source changes the sample identity.
    identity = {
        "snapshot": source_snapshot(paths),
        "sources": [(path.path, path.format, path.pattern) for path in paths],
        "sampling": [source.stat_sampling_config() for source in sources],
        "budget": config.model_params.get("data_stat_nbatch", DEFAULT_STAT_NBATCH),
    }
    path = root.scope(identity)
    if root.mode == "r" and not path.is_dir():
        raise ValueError(
            f"Read-only statistics cache {root} has no matching sample for task "
            f"{task.key!r}. Set stat_file_mode='update' to compute it."
        )
    return path


def _settings_key(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


class _StatCache(DPPath):
    """Read and publish complete calibration groups in a scoped store."""

    def scope(self, settings: dict) -> _StatCache:
        """Separate statistics with different physical or sampling dependencies."""
        return self / _settings_key(settings)

    def item_key(self, name: str, settings: dict) -> str:
        """Name a single measurement within a shared calibration group."""
        return f"{name}_{_settings_key(settings)}"

    def load_required_items(
        self,
        names: Sequence[str],
    ) -> dict[str, np.ndarray] | None:
        """Load a complete group of statistics datasets.

        Parameters
        ----------
        names
            Dataset names that form one indivisible statistics group.

        Returns
        -------
        dict[str, numpy.ndarray] or None
            Loaded arrays when every dataset exists. ``None`` indicates that the
            group must be recomputed in update mode or that caching is disabled.

        Raises
        ------
        FileNotFoundError
            If a read-only cache is missing one or more required datasets.
        """
        if (self / _INPUT_TRANSACTION_MARKER).is_file():
            if self.mode == "r":
                raise FileNotFoundError(
                    f"Read-only statistics cache {self} contains an incomplete "
                    "input-statistics transaction."
                )
            return None
        return self._load_arrays(names)

    def _load_arrays(self, names: Sequence[str]) -> dict[str, np.ndarray] | None:
        missing = [name for name in names if not (self / name).is_file()]
        if missing:
            if self.mode == "r":
                missing_items = ", ".join(repr(name) for name in missing)
                raise FileNotFoundError(
                    f"Read-only statistics cache {self} is missing required "
                    f"item(s): {missing_items}."
                )
            return None
        return {name: (self / name).load_numpy() for name in names}

    def save_items(self, items: Mapping[str, np.ndarray]) -> None:
        """Persist named arrays when a statistics cache is configured."""
        if self.mode == "r":
            raise ValueError("Cannot write to a read-only statistics cache.")
        if len(items) > 1:
            _replace_items(
                self, list(items), list(items.items()), _INPUT_TRANSACTION_MARKER
            )
            return
        if isinstance(self, DPOSPath):
            self.mkdir(parents=True, exist_ok=True)
        for name, values in items.items():
            item = self / name
            if isinstance(item, DPOSPath):
                from deepmd.files.publication import (
                    staged_file_path,
                )

                with staged_file_path(str(item)) as staged:
                    DPOSPath(staged, mode="a").save_numpy(values)
            else:
                item.save_numpy(values)

    def load_observed_types(self) -> list[str] | None:
        """Read element names stored as strings or HDF5 byte arrays."""
        items = self.load_required_items(["observed_type"])
        if items is None:
            return None
        return [
            name.decode() if isinstance(name, bytes) else name
            for name in items["observed_type"].tolist()
        ]

    def save_observed_types(self, elements: list[str]) -> None:
        """Store element names as fixed-width bytes for both cache formats."""
        self.save_items({"observed_type": np.asarray(elements, dtype="S")})

    def _load_paired_items(
        self,
        pairs: Sequence[tuple[str, str]],
    ) -> dict[str, np.ndarray] | None:
        """Load complete pairs from an uninterrupted statistics transaction.

        Read-only caches must contain every requested pair. Update mode allows
        both datasets to be absent for an output without observations. A partial
        pair or transaction marker invalidates the entire group, even when all
        pairs were written before an interruption.

        Parameters
        ----------
        pairs
            Dataset-name pairs that represent independently optional outputs.

        Returns
        -------
        dict[str, numpy.ndarray] or None
            Arrays for every represented pair. ``None`` indicates that the cache
            contains no represented pair or must be recomputed in update mode.

        Raises
        ------
        FileNotFoundError
            If a read-only cache is missing any requested dataset.
        """
        marker = self / _PAIR_TRANSACTION_MARKER
        if marker.is_file() or marker.is_dir():
            if self.mode == "r":
                raise FileNotFoundError(
                    f"Read-only statistics cache {self} contains an incomplete "
                    "output-statistics transaction."
                )
            return None

        if self.mode != "r":
            pairs = [
                pair for pair in pairs if any((self / name).is_file() for name in pair)
            ]
        names = [name for pair in pairs for name in pair]
        return self._load_arrays(names) if names else None

    def load_output_stats(
        self,
        settings: Mapping[str, Mapping[str, np.ndarray]],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
        """Reuse complete output pairs fitted under the requested settings."""
        pairs = [(f"bias_atom_{key}", f"std_atom_{key}") for key in settings]
        items = self._load_paired_items(pairs)
        if items is None:
            return None
        bias, std = {}, {}
        for key, policy in settings.items():
            if f"bias_atom_{key}" not in items:
                continue
            names = [f"{field}_{key}" for field in policy]
            stored = self._load_arrays([*names, f"output_shape_{key}"])
            if stored is None:
                return None
            for name, (field, expected) in zip(names, policy.items(), strict=True):
                if np.array_equal(stored[name], expected, equal_nan=True):
                    continue
                if self.mode == "r":
                    label = field.removeprefix("output_").replace("_", " ")
                    raise ValueError(
                        f"Read-only statistics cache {self} has different {label} "
                        f"for output {key!r}. Set stat_file_mode='update' to recompute it."
                    )
                return None
            offset = items[f"bias_atom_{key}"]
            scale = items[f"std_atom_{key}"]
            if (
                offset.ndim < 2
                or offset.shape[0] != len(policy["output_type_mask"])
                or not np.array_equal(offset.shape, stored[f"output_shape_{key}"])
                or offset.shape != scale.shape
                or offset.dtype.kind not in "fiu"
                or scale.dtype.kind not in "fiu"
                or not np.isfinite(offset).all()
                or not np.isfinite(scale).all()
                or np.any(scale < 0)
            ):
                if self.mode == "r":
                    raise ValueError(
                        f"Invalid cached bias or scale for output {key!r} at {self}."
                    )
                return None
            bias[key] = offset
            std[key] = scale
        return bias, std

    def save_output_stats(
        self,
        settings: Mapping[str, Mapping[str, np.ndarray]],
        bias: Mapping[str, np.ndarray],
        std: Mapping[str, np.ndarray],
    ) -> None:
        """Publish fitted outputs and their settings, retiring any absent pairs."""
        if bias.keys() != std.keys() or not bias.keys() <= settings.keys():
            raise ValueError("Output statistics require matching bias and scale keys.")
        names = []
        items = []
        for key, policy in settings.items():
            names.extend(
                f"{field}_{key}"
                for field in ("bias_atom", "std_atom", "output_shape", *policy)
            )
            if key in bias:
                items.append((f"output_shape_{key}", np.asarray(bias[key].shape)))
                items.append((f"bias_atom_{key}", bias[key]))
                items.append((f"std_atom_{key}", std[key]))
                items.extend(
                    (f"{field}_{key}", value) for field, value in policy.items()
                )
        _replace_items(self, names, items, _PAIR_TRANSACTION_MARKER)


class DirectoryCache(_StatCache, DPOSPath):
    """Statistics stored as NumPy files in a directory."""


class HDF5Cache(_StatCache, DPH5Path):
    """Statistics stored under one HDF5 group."""


def _replace_items(
    path: DPPath,
    requested_names: Sequence[str],
    ordered_items: Sequence[tuple[str, np.ndarray]],
    marker_key: str,
) -> None:
    """Replace validated datasets using the cache's recoverable transaction."""
    if path.mode == "r":
        raise ValueError("Cannot write to a read-only statistics cache.")
    if isinstance(path, DPH5Path):
        entries: dict[str, np.ndarray | None] = dict.fromkeys(requested_names)
        entries.update(ordered_items)
        path.replace_datasets(entries, marker=marker_key)
        return
    if isinstance(path, DPOSPath):
        path.mkdir(parents=True, exist_ok=True)
        _replace_os_items(
            path,
            requested_names,
            ordered_items,
            marker_key,
        )
        return
    raise TypeError(f"Unsupported statistics-cache path type: {type(path).__name__}.")


def _replace_os_items(
    path: DPOSPath,
    requested_names: Sequence[str],
    ordered_items: Sequence[tuple[str, np.ndarray]],
    marker_key: str,
) -> None:
    """Replace directory datasets while retaining an interruption marker."""
    marker = path / marker_key
    assert isinstance(marker, DPOSPath)
    if marker.is_dir():
        raise ValueError(f"Statistics transaction marker {marker} is a directory.")
    if not marker.is_file():
        marker.save_numpy(np.array([1], dtype=np.uint8))

    for name in requested_names:
        item = path / name
        assert isinstance(item, DPOSPath)
        item.path.unlink(missing_ok=True)
    for name, value in ordered_items:
        (path / name).save_numpy(value)

    marker.path.unlink()


class _H5StatFile:
    """Own one HDF5 handle for a single statistics initialization scope."""

    def __init__(self, path: Path, mode: StatFileMode) -> None:
        import h5py

        self.path = path
        self.mode = mode
        self._writable = not path.exists()
        self._file = h5py.File(path, "a" if self._writable else "r")

    def file(self, *, write: bool = False) -> h5py.File:
        """Return the live handle, promoting it for a requested write."""
        if not self._file.id.valid:
            raise RuntimeError("The statistics HDF5 file is closed.")
        if write:
            self._promote_to_writer()
        return self._file

    def close(self) -> None:
        """Close the owned handle if it remains open."""
        if self._file.id.valid:
            self._file.close()

    def _promote_to_writer(self) -> None:
        import h5py

        if self.mode == "read":
            raise ValueError("Cannot write to a read-only statistics cache.")
        if self._writable:
            return
        self._file.close()
        self._file = h5py.File(self.path, "r+")
        self._writable = True


class _H5StatPath(HDF5Cache):
    """Provide a non-owning DPPath view over a scoped HDF5 handle."""

    def __init__(self, owner: _H5StatFile, name: str) -> None:
        self._owner = owner
        self._name = name
        self.mode = "r" if owner.mode == "read" else "a"
        self.root_path = str(owner.path)

    @property
    def root(self) -> h5py.File:
        return self._owner.file()

    def writable_file(self) -> h5py.File:
        return self._owner.file(write=True)

    def _at(self, name: str) -> _H5StatPath:
        return type(self)(self._owner, name)
