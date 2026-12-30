# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scoped access to persistent training-statistics caches."""

from __future__ import (
    annotations,
)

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

import h5py
import numpy as np

from deepmd.data.paths import (
    DPH5Path,
    DPOSPath,
    DPPath,
)
from deepmd.files import (
    FileIdentity,
    file_identity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )

StatFileMode = Literal["read", "update"]

_HDF5_SUFFIXES = {".h5", ".hdf5"}
_PAIR_TRANSACTION_MARKER = "__deepmd_output_stat_transaction__"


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
) -> Iterator[DPPath | None]:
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
        root: DPPath = DPOSPath(target, mode="r" if spec.mode == "read" else "a")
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


def load_required_items(
    path: DPPath | None,
    names: Sequence[str],
) -> dict[str, np.ndarray] | None:
    """Load a complete group of statistics datasets.

    Parameters
    ----------
    path
        Statistics-cache root used by the current consumer.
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
    if path is None:
        return None
    missing = [name for name in names if not (path / name).is_file()]
    if missing:
        if path.mode == "r":
            missing_items = ", ".join(repr(name) for name in missing)
            raise FileNotFoundError(
                f"Read-only statistics cache {path} is missing required "
                f"item(s): {missing_items}."
            )
        return None
    return {name: (path / name).load_numpy() for name in names}


def save_items(path: DPPath | None, items: Mapping[str, np.ndarray]) -> None:
    """Persist named arrays when a statistics cache is configured."""
    if path is None:
        return
    path.mkdir(parents=True, exist_ok=True)
    for name, values in items.items():
        (path / name).save_numpy(values)


def load_observed_types(path: DPPath | None) -> list[str] | None:
    """Read element names stored as strings or HDF5 byte arrays."""
    items = load_required_items(path, ["observed_type"])
    if items is None:
        return None
    return [
        name.decode() if isinstance(name, bytes) else name
        for name in items["observed_type"].tolist()
    ]


def save_observed_types(path: DPPath | None, elements: list[str]) -> None:
    """Store element names as fixed-width bytes for both cache formats."""
    save_items(path, {"observed_type": np.asarray(elements, dtype="S")})


def load_paired_items(
    path: DPPath | None,
    pairs: Sequence[tuple[str, str]],
) -> dict[str, np.ndarray] | None:
    """Load complete pairs from an uninterrupted statistics transaction.

    Read-only caches must contain every requested pair. Update mode allows
    both datasets to be absent for an output without observations. A partial
    pair or transaction marker invalidates the entire group, even when all
    pairs were written before an interruption.

    Parameters
    ----------
    path
        Statistics-cache root used by the current consumer.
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
    if path is None:
        return None

    marker = path / _PAIR_TRANSACTION_MARKER
    if marker.is_file() or marker.is_dir():
        if path.mode == "r":
            raise FileNotFoundError(
                f"Read-only statistics cache {path} contains an incomplete "
                "output-statistics transaction."
            )
        return None

    if path.mode != "r":
        pairs = [
            pair for pair in pairs if any((path / name).is_file() for name in pair)
        ]
    names = [name for pair in pairs for name in pair]
    return load_required_items(path, names) if names else None


def _output_stat_preset(assigned_bias: np.ndarray | None) -> np.ndarray:
    """Canonical per-type constraints with an empty array for no assignment."""
    if assigned_bias is None or np.isnan(assigned_bias).all():
        return np.empty(0, dtype=np.float64)
    values = np.asarray(assigned_bias, dtype=np.float64)
    return values.reshape(values.shape[0], -1)


def load_output_stats(
    path: DPPath | None,
    keys: Sequence[str],
    assigned_bias: Mapping[str, np.ndarray | None],
    *,
    type_mask: np.ndarray,
    stats_distinguish_types: bool = True,
    intensive: bool = False,
) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    """Load output statistics computed with the same preset constraints.

    A changed constraint requires refitting the whole output because both the
    unassigned types and the residual deviation depend on the assigned values.
    Every cached output must match the retained type mask, fitting mode and
    preset record. An empty preset denotes an unconstrained fit.

    Parameters
    ----------
    path
        Statistics-cache root, or None when caching is disabled.
    keys
        Requested output names.
    assigned_bias
        Per-output constraints with shape (ntypes, ...), NaN for unassigned
        types, or None for an unconstrained output.
    intensive
        Whether the fitted output is a mean over retained atoms.
    stats_distinguish_types
        Whether to fit separate statistics for each atom type.
    type_mask
        Retained atom types for fitted outputs, including all types when unmasked.

    Returns
    -------
    tuple[dict[str, numpy.ndarray] or None, dict[str, numpy.ndarray] or None]
        Bias and standard deviation, or (None, None) when recomputation is needed.

    Raises
    ------
    FileNotFoundError
        If a read-only cache is incomplete or lacks preset records.
    ValueError
        If the cached constraints, type mask or fitting mode do not match
        the requested fit in read-only mode.
    """
    pairs = [(f"bias_atom_{key}", f"std_atom_{key}") for key in keys]
    items = load_paired_items(path, pairs)
    if items is None or path is None:
        return None, None
    cached_keys = [key for key in keys if f"bias_atom_{key}" in items]
    presets = load_required_items(path, [f"preset_bias_{key}" for key in cached_keys])
    if presets is None:
        return None, None
    policies = {
        "type_mask": type_mask,
        "fitting_mode": np.array([stats_distinguish_types, intensive]),
    }
    for key in cached_keys:
        for field, expected in policies.items():
            record = path / f"output_{field}_{key}"
            if record.is_file() and np.array_equal(record.load_numpy(), expected):
                continue
            if path.mode == "r":
                raise ValueError(
                    f"The cached {field.replace('_', ' ')} for {key!r} in {path} "
                    "is missing or differs from the requested value. "
                    "Set stat_file_mode='update' to recompute it."
                )
            return None, None
        if not np.array_equal(
            presets[f"preset_bias_{key}"],
            _output_stat_preset(assigned_bias[key]),
            equal_nan=True,
        ):
            if path.mode == "r":
                raise ValueError(
                    f"Read-only statistics cache {path} has different preset "
                    f"constraints for output {key!r}. Set stat_file_mode='update' "
                    "to recompute it."
                )
            return None, None
    return (
        {key: items[f"bias_atom_{key}"] for key in cached_keys},
        {key: items[f"std_atom_{key}"] for key in cached_keys},
    )


def save_output_stats(
    path: DPPath,
    keys: Sequence[str],
    bias: Mapping[str, np.ndarray],
    std: Mapping[str, np.ndarray],
    assigned_bias: Mapping[str, np.ndarray | None],
    *,
    type_mask: np.ndarray,
    stats_distinguish_types: bool = True,
    intensive: bool = False,
) -> None:
    """Replace output statistics and their preset records in one transaction.

    Parameters
    ----------
    path
        Writable statistics-cache root.
    keys
        Requested output names, including outputs without available labels.
    bias
        Computed per-type biases for the outputs with available labels.
    std
        Standard deviations for the same outputs as bias.
    assigned_bias
        Per-output constraints with shape (ntypes, ...), NaN for unassigned
        types, or None for an unconstrained output.
    intensive
        Whether the fitted output is a mean over retained atoms.
    stats_distinguish_types
        Whether to fit separate statistics for each atom type.
    type_mask
        Retained atom types for fitted outputs.

    Raises
    ------
    ValueError
        If keys are duplicated, bias and std have different or unrequested
        outputs, or the cache is read-only.
    """
    if (
        len(keys) != len(set(keys))
        or set(bias) != set(std)
        or not set(bias) <= set(keys)
    ):
        raise ValueError(
            "Output statistics require unique requested keys and matching "
            "bias/std outputs drawn from those keys."
        )
    prefixes = (
        "bias_atom",
        "std_atom",
        "preset_bias",
        "output_stat_full_scan",
        "output_type_mask",
        "output_fitting_mode",
    )
    names = [f"{prefix}_{key}" for prefix in prefixes for key in keys]
    items = {
        **{f"output_type_mask_{key}": type_mask for key in bias},
        **{
            f"output_fitting_mode_{key}": np.array([stats_distinguish_types, intensive])
            for key in bias
        },
        **{f"bias_atom_{key}": value for key, value in bias.items()},
        **{f"std_atom_{key}": value for key, value in std.items()},
        **{
            f"preset_bias_{key}": _output_stat_preset(assigned_bias[key])
            for key in bias
        },
    }
    _replace_items(path, names, list(items.items()))


def _replace_items(
    path: DPPath,
    requested_names: Sequence[str],
    ordered_items: Sequence[tuple[str, np.ndarray]],
) -> None:
    """Replace validated datasets using the cache's recoverable transaction."""
    if path.mode == "r":
        raise ValueError("Cannot write to a read-only statistics cache.")
    path.mkdir(parents=True, exist_ok=True)
    if isinstance(path, DPH5Path):
        _replace_h5_items(
            path.writable_file(),
            path._connect_path,
            requested_names,
            ordered_items,
        )
        return
    if isinstance(path, DPOSPath):
        _replace_os_items(
            path,
            requested_names,
            ordered_items,
        )
        return
    raise TypeError(f"Unsupported statistics-cache path type: {type(path).__name__}.")


def _replace_h5_items(
    file: h5py.File,
    connect_path: Callable[[str], str],
    requested_names: Sequence[str],
    ordered_items: Sequence[tuple[str, np.ndarray]],
) -> None:
    """Replace HDF5 datasets while retaining an interruption marker."""
    marker_name = connect_path(_PAIR_TRANSACTION_MARKER)
    if marker_name not in file:
        file.create_dataset(marker_name, data=np.array([1], dtype=np.uint8))
    file.flush()

    for name in requested_names:
        item_name = connect_path(name)
        if item_name in file:
            del file[item_name]
    for name, value in ordered_items:
        file.create_dataset(connect_path(name), data=value)
    file.flush()

    del file[marker_name]
    file.flush()


def _replace_os_items(
    path: DPOSPath,
    requested_names: Sequence[str],
    ordered_items: Sequence[tuple[str, np.ndarray]],
) -> None:
    """Replace directory datasets while retaining an interruption marker."""
    marker = path / _PAIR_TRANSACTION_MARKER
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
        if self.mode == "read":
            raise ValueError("Cannot write to a read-only statistics cache.")
        if self._writable:
            return
        self._file.close()
        self._file = h5py.File(self.path, "r+")
        self._writable = True


class _H5StatPath(DPH5Path):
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
