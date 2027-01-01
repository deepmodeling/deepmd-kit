# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stream source model representations into a verified HDF5 file."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    nullcontext,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.data import (
    open_dataset,
)
from deepmd.data.paths import (
    system_files,
)
from deepmd.files import (
    InputFile,
    check_output_paths,
    staged_file_path,
)
from deepmd.infer.batching import (
    windows,
)
from deepmd.infer.prediction import (
    Session,
    open_session,
)
from deepmd.loggers import (
    log_destinations,
)
from deepmd.pretrained import (
    resolve_model_path,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    import h5py

    from deepmd.data.batch import (
        SampleBatch,
    )
    from deepmd.data.dataset import (
        Dataset,
    )
    from deepmd.data.lmdb import (
        LmdbSource,
    )
    from deepmd.data.npy import (
        NpySource,
    )
    from deepmd.quantities import (
        ModelOutputs,
    )
    from deepmd.structures import (
        FrameRequirements,
    )


log = logging.getLogger(__name__)
_FEATURES = ("descriptor", "atomic_feature", "structural_feature")
_PRECISIONS = {"fp32": np.float32, "fp64": np.float64, "native": None}
_UNKNOWN_SYSTEM = -1


def write_embeddings(
    model: str | Path | Session,
    sources: str | Path | Sequence[str | Path],
    output: str | Path,
    *,
    task: str | None = None,
    dtype: str = "fp32",
) -> None:
    """Write atomic descriptors, fitting inputs and their frame sums to HDF5.

    Parameters
    ----------
    model : path or Session
        Source checkpoint (.pt) or a borrowed source session. The selected
        nonmagnetic task must supply all three representations.
    sources : path or sequence of paths
        NPY or LMDB systems, a directory or a text file listing systems.
        Repeated sources have distinct indices. Reference labels are optional.
    output : path
        Destination file, replaced only after all groups pass validation.
    task : str, optional
        Checkpoint task or alias. An open session already selects its task.
    dtype : {"fp32", "fp64", "native"}, default: "fp32"
        File precision. The model computes the structural sum before casting.
    """
    if dtype not in _PRECISIONS:
        raise ValueError(f"Expected one of {tuple(_PRECISIONS)}, got {dtype!r}")
    if isinstance(model, Session):
        if task is not None or model.deployed:
            raise ValueError("Expected a source session with its task already selected")
        context = nullcontext(model)
    else:
        checkpoint = resolve_model_path(model, suffixes=(".pt",))
        if not checkpoint.endswith(".pt"):
            raise ValueError(f"Expected a .pt checkpoint, got {checkpoint!r}")
        context = open_session(checkpoint, task=task)

    target = Path(output)
    with context as session:
        if "spin" in session.input_specs:
            raise ValueError("Embedding extraction requires a nonmagnetic model")
        evaluate = session.prepare(features=_FEATURES)
        inputs = [session.source_file] if session.source_file is not None else []
        if isinstance(sources, (str, Path)) and Path(sources).is_file():
            inputs.append(InputFile(sources))
        with open_dataset(sources) as dataset:
            outputs = [target, *log_destinations()]
            check_output_paths(
                outputs, chain(inputs, system_files(dataset.paths, outputs=outputs))
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with staged_file_path(target.parent.resolve() / target.name) as staged:
                _save(staged, session, dataset, evaluate.frame_requirements, dtype)
    log.info("Saved embeddings to %s", output)


def _save(
    path: str,
    session: Session,
    dataset: Dataset,
    requirements: FrameRequirements,
    dtype: str,
) -> None:
    """Write original source identities and verify them in an independent read."""
    import h5py

    metadata = {
        "task": session.task or "",
        "type_map": session.type_map,
        "sources": tuple(map(str, dataset.paths)),
        "dtype": dtype,
    }
    widths = tuple(_fixed_width(source.slot_counts) for source in dataset.index)
    read = dataset.reader(type_map=session.type_map, frames=requirements)
    with h5py.File(path, "w", track_order=True) as stream:
        stream.attrs.update(metadata)
        batches = windows(dataset.index, read)
        features = _write(stream, session, dataset, batches, widths, dtype)
    with h5py.File(path, "r") as stream:
        _verify(stream, dataset, metadata, widths, features)


def _fixed_width(counts: int | np.ndarray | None) -> int | None:
    """Only an index covering the entire source can establish a dense layout."""
    if isinstance(counts, np.ndarray):
        return int(counts[0]) if counts.size and counts.min() == counts.max() else None
    return counts


def _systems(
    ids: np.ndarray | None, indices: np.ndarray
) -> Iterator[tuple[int, slice | np.ndarray]]:
    """Group one window by system without changing the order within a group."""
    if ids is None:
        yield _UNKNOWN_SYSTEM, slice(None)
        return
    systems = ids[indices]
    if np.all(systems == systems[0]):
        yield int(systems[0]), slice(None)
        return
    order = np.argsort(systems, kind="stable")
    breaks = np.flatnonzero(np.diff(systems[order])) + 1
    for rows in sorted(np.split(order, breaks), key=lambda group: group[0]):
        yield int(systems[rows[0]]), rows


def _write(
    stream: h5py.File,
    session: Session,
    dataset: Dataset,
    batches: Iterator[SampleBatch],
    widths: tuple[int | None, ...],
    dtype: str,
) -> dict[str, tuple[int, np.dtype]]:
    """Retain names across windows while opening only the current group."""
    names: dict[tuple[int, int], str] = {}
    suffixes: dict[str, int] = {}
    features = {}
    for batch in batches:
        source = batch.selection.source_index
        keys = np.asarray(batch.selection.frame_indices, dtype=np.int64)
        result = session.predict(batch.frames, features=_FEATURES)
        if not features:
            features = {
                name: (
                    session.feature_specs[name].axes[-1],
                    np.dtype(_PRECISIONS[dtype] or result[name].dtype),
                )
                for name in _FEATURES
            }
        starts, counts = _slot_ranges(batch)
        for system, rows in _systems(dataset.index[source].system_ids, keys):
            pair = source, system
            if pair not in names:
                path = dataset.paths[source]
                base = path.name or "system"
                if system != _UNKNOWN_SYSTEM:
                    base += f"_{system}"
                suffix = suffixes.get(base, 0)
                name = base if not suffix else f"{base}_{suffix}"
                while name in stream:
                    suffix += 1
                    name = f"{base}_{suffix}"
                suffixes[base] = suffix + 1
                names[pair] = name
                stream.create_group(name).attrs.update(
                    system=str(path),
                    source_index=source,
                    system_id=system,
                    layout="dense" if widths[source] is not None else "packed",
                )
            group = stream[names[pair]]
            fields = _select(
                batch,
                result,
                rows,
                keys[rows],
                starts[rows],
                counts[rows],
                widths[source],
            )
            _append(group, fields, features)
            del fields
        del result, batch
    return features


def _slot_ranges(batch: SampleBatch) -> tuple[np.ndarray, np.ndarray]:
    """Locate original slots, including vacancies, in the flat batch buffer."""
    frames = batch.frames
    offsets = frames.slot_offsets
    if offsets is not None:
        return offsets[:-1], np.diff(offsets)
    width = frames.positions.shape[1]
    counts = batch.source_slot_counts
    if counts is None:
        counts = np.full(frames.nframes, width, dtype=np.int64)
    return np.arange(frames.nframes, dtype=np.int64) * width, counts


def _select(
    batch: SampleBatch,
    result: ModelOutputs,
    rows: slice | np.ndarray,
    keys: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    width: int | None,
) -> dict[str, np.ndarray]:
    """Apply one row mapping to all atomic values and their masks."""
    frames = batch.frames
    types = np.broadcast_to(frames.atom_types, frames.positions.shape[:-1])
    contributors = result.contributions("structural_feature")
    if contributors is None:
        raise ValueError("Missing structural_feature contribution rows")
    offsets = np.cumsum(np.r_[0, counts])
    slots = slice(None)
    if offsets[-1] != types.size:
        # Translate each packed interval to its start in the incoming batch.
        slots = np.arange(offsets[-1], dtype=np.int64) + np.repeat(
            starts - offsets[:-1], counts
        )
    shape = (len(keys), width) if width is not None else (offsets[-1],)

    def select(values: np.ndarray) -> np.ndarray:
        tail = values.shape[types.ndim :]
        return values.reshape(-1, *tail)[slots].reshape(*shape, *tail)

    fields = {
        "frame": keys,
        "atom_types": select(types).astype(np.int32),
        "structural_feature_contributors": select(contributors),
        "structural_feature": result["structural_feature"][rows],
        "structural_feature_valid": result.valid("structural_feature")[rows],
    }
    if width is None:
        fields["slot_offsets"] = offsets
    for key in ("descriptor", "atomic_feature"):
        fields[key] = select(result[key])
        fields[f"{key}_valid"] = select(result.valid(key))
    return fields


def _append(
    group: h5py.Group,
    fields: dict[str, np.ndarray],
    features: dict[str, tuple[int, np.dtype]],
) -> None:
    """Cast the completed reductions and extend the datasets on their row axes."""
    for key, (channels, precision) in features.items():
        valid = fields[f"{key}_valid"]
        values = fields[key]
        if values.shape != (*valid.shape, channels):
            raise ValueError(
                f"Expected {channels} channels for {key} in {group.name}, got {values.shape}"
            )
        with np.errstate(over="ignore"):
            values = values.astype(precision, copy=False)
        invalid = valid & ~np.isfinite(values).all(axis=-1)
        if invalid.any():
            row = np.nonzero(invalid)[0][0]
            if key != "structural_feature" and "slot_offsets" in fields:
                row = np.searchsorted(fields["slot_offsets"], row, side="right") - 1
            raise ValueError(
                f"Nonfinite {key} in {group.name}, frame {fields['frame'][row]} "
                f"at {precision} precision"
            )
        fields[key] = values
    if "slot_offsets" in fields and "atom_types" in group:
        fields["slot_offsets"] = fields["slot_offsets"][1:] + len(group["atom_types"])
    for key, array in fields.items():
        if key not in group:
            group.create_dataset(
                key,
                data=array,
                maxshape=(None, *array.shape[1:]),
                compression="gzip",
                shuffle=True,
            )
        else:
            column = group[key]
            start = len(column)
            column.resize(start + len(array), axis=0)
            column[start:] = array
    group.attrs["nframes"] = len(group["frame"])


def _verify(
    stream: h5py.File,
    dataset: Dataset,
    metadata: dict[str, str | tuple[str, ...]],
    widths: tuple[int | None, ...],
    features: dict[str, tuple[int, np.dtype]],
) -> None:
    """Verify the closed file against the source indices in bounded blocks."""
    for key, value in metadata.items():
        if not np.array_equal(stream.attrs[key], value):
            raise ValueError(f"Incorrect embedding attribute {key!r}")
    totals = [0] * len(dataset.paths)
    seen = set()
    for group in stream.values():
        attrs = group.attrs
        index, system = int(attrs["source_index"]), int(attrs["system_id"])
        if (index, system) in seen or not 0 <= index < len(dataset.paths):
            raise ValueError(f"Invalid source or duplicate system in {group.name}")
        seen.add((index, system))
        if attrs["system"] != str(dataset.paths[index]):
            raise ValueError(f"Incorrect source path in {group.name}")
        count = int(attrs["nframes"])
        width = widths[index]
        layout = "dense" if width is not None else "packed"
        if attrs["layout"] != layout or count <= 0:
            raise ValueError(f"Invalid {layout} layout or frame count in {group.name}")
        _verify_columns(group, count, width, features)
        _verify_keys(group, dataset.index[index], system, count)
        _verify_slots(group, len(metadata["type_map"]))
        totals[index] += count
    # Strict ordering and unique system ownership exclude duplicates. The
    # independent source cardinalities then establish complete coverage.
    for index, source in enumerate(dataset.index):
        if totals[index] != source.nframes:
            raise ValueError(
                f"Expected {source.nframes} frames in {source.path}, got {totals[index]}"
            )


def _verify_columns(
    group: h5py.Group,
    count: int,
    width: int | None,
    features: dict[str, tuple[int, np.dtype]],
) -> None:
    """Check every axis and element type against the source and model."""
    slots = (count, width) if width is not None else (len(group["atom_types"]),)
    expected = {
        "frame": ((count,), np.int64),
        "atom_types": (slots, np.int32),
        "structural_feature_contributors": (slots, np.bool_),
    }
    if width is None:
        expected["slot_offsets"] = ((count + 1,), np.int64)
    for key, (channels, dtype) in features.items():
        extent = (count,) if key == "structural_feature" else slots
        expected[key] = ((*extent, channels), dtype)
        expected[f"{key}_valid"] = (extent, np.bool_)
    for key, (shape, dtype) in expected.items():
        if group[key].shape != shape or group[key].dtype != dtype:
            raise ValueError(
                f"Expected {group.name}/{key} with shape {shape} and dtype {dtype}"
            )


def _verify_keys(
    group: h5py.Group,
    source: NpySource | LmdbSource,
    system: int,
    count: int,
) -> None:
    """Check membership and coverage without decoding any input record again."""
    previous = -1
    for start in range(0, count, 8192):
        stop = min(count, start + 8192)
        keys = group["frame"][start:stop]
        if (
            keys[0] <= previous
            or keys[-1] >= source.nframes
            or (np.diff(keys) <= 0).any()
        ):
            raise ValueError(f"Invalid original frame order in {group.name}")
        previous = keys[-1]
        ids = source.system_ids
        expected_ids = _UNKNOWN_SYSTEM if ids is None else ids[keys]
        if np.any(expected_ids != system):
            raise ValueError(f"Incorrect system for frames in {group.name}")
        if "slot_offsets" in group:
            offsets = group["slot_offsets"][start : stop + 1]
            counts = np.diff(offsets)
            if (
                (start == 0 and offsets[0] != 0)
                or (stop == count and offsets[-1] != len(group["atom_types"]))
                or (counts <= 0).any()
                or (
                    source.slot_counts is not None
                    and np.any(counts != source.slot_counts[keys])
                )
            ):
                raise ValueError(f"Invalid slot_offsets in {group.name}")


def _verify_slots(group: h5py.Group, ntypes: int) -> None:
    """Check the model type range and each atomic mask against the original slots."""
    types = group["atom_types"]
    descriptor = group["descriptor_valid"]
    atomic = group["atomic_feature_valid"]
    contributors = group["structural_feature_contributors"]
    for block in types.iter_chunks():
        indices = types[block]
        if np.any((indices < -1) | (indices >= ntypes)):
            raise ValueError(f"Invalid atom_types in {group.name}")
        valid = atomic[block]
        if np.any((descriptor[block] | valid) & (indices == -1)):
            raise ValueError(f"Valid features on vacant slots in {group.name}")
        if np.any(contributors[block] & ~valid):
            raise ValueError(f"Undefined atomic features contribute in {group.name}")
