# SPDX-License-Identifier: LGPL-3.0-or-later
"""Preallocated LMDB batch decoding and array collation."""

from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import array_api_compat
import lmdb
import numpy as np

from deepmd.data.distance import (
    compute_min_pair_margin_batch,
)
from deepmd.data.fields import (
    batch_find_flag,
    frame_type_counts,
)

from .fields import (
    LmdbDecodeConfig,
    _derived_half_thresholds,
    _periodic_cells,
    _requirement_dtype,
    _resolve_frame_dtype,
    decode_lmdb_frame,
    padded_hessian,
)
from .layout import (
    BatchLayout,
    _pad_fill_value,
    per_atom_strides,
    resolve_per_atom_keys,
)


def _resolve_derived_batch(
    batch: dict[str, Any],
    key: str,
    requirement: Any,
    config: LmdbDecodeConfig,
    layout: "BatchLayout",
) -> None:
    """Resolve one derived field from the assembled arrays of a batch.

    The batch holds the same structural data as its frames, and taking the
    field here lets the geometric scan cross the frames of the batch in one
    pass. The value settles the frame against the window the requirement
    declares, exactly as the per-frame
    :func:`_resolve_derived_requirement` does, and equals the minimum pair
    margin whenever that margin decides the frame; a frame the window accepts
    may carry a larger margin that it reaches, because the scan stops once
    the side is known.

    Parameters
    ----------
    batch : dict[str, Any]
        Assembled batch, modified in place.
    key : str
        Name of the derived field.
    requirement : Any
        Its data requirement.
    config : LmdbDecodeConfig
        Decoder state, which fixes the field dtype and the number of types.
    layout : BatchLayout
        Where each frame's per-atom rows are, which tells a ragged batch from
        a rectangular one.
    """
    if key != "pair_margin":
        raise ValueError(f"Unsupported derived LMDB field {key!r}")

    coord = batch.get("coord")
    atype = batch.get("atype")
    if not isinstance(coord, np.ndarray) or not isinstance(atype, np.ndarray):
        batch.pop(key, None)
        batch[f"find_{key}"] = np.float32(0.0)
        return

    # The distance scan recognizes exact zero cells. Apply the reader's
    # tolerance without changing the source cells exposed in the batch.
    boxes = batch.get("box")
    if boxes is not None:
        periodic = _periodic_cells(boxes)
        if not periodic.all():
            boxes = np.where(periodic[:, None], boxes, 0.0) if periodic.any() else None
    margins = compute_min_pair_margin_batch(
        coord,
        boxes,
        atype,
        _derived_half_thresholds(requirement, config),
        n_node=layout.n_node if layout.ragged else None,
        screened=True,
    )
    batch[key] = margins.reshape(-1, 1).astype(
        _resolve_frame_dtype(config, key), copy=False
    )
    batch[f"find_{key}"] = np.float32(1.0)


def _allocate_lmdb_batch(
    frame: dict[str, Any],
    batch_size: int,
    layout: BatchLayout,
) -> dict[str, Any]:
    """Allocate a contiguous NumPy batch from the first decoded frame.

    Per-atom fields are allocated at the length :class:`BatchLayout` gives
    them: one padded row per frame, or one concatenated run over the batch.
    """
    batch: dict[str, Any] = {}
    for key, value in frame.items():
        if key.startswith("find_"):
            batch[key] = np.float32(float(value))
        elif key == "fid":
            batch[key] = [None] * batch_size
            batch[key][0] = value
        elif key == "type":
            continue
        elif value is None:
            batch[key] = None
        elif key in layout.strides:
            array = np.asarray(value)
            head = (
                (layout.field_length(key),)
                if layout.ragged
                else (batch_size, layout.field_length(key))
            )
            destination = np.full(
                (*head, *array.shape[1:]),
                _pad_fill_value(key),
                dtype=array.dtype,
            )
            destination[layout.frame_index(0, key)] = array
            batch[key] = destination
        else:
            array = np.asarray(value)
            destination = np.empty((batch_size, *array.shape), dtype=array.dtype)
            destination[0] = array
            batch[key] = destination
    return batch


def _promote_batch_field(
    batch: dict[str, Any],
    field: str,
    layout: BatchLayout,
    frames_written: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Widen one batch field's dtype in place, preserving what was written.

    The replacement is prefilled with the field's padding value rather than
    zeroed, so that entries not yet written keep the marker the allocation gave
    them; for ``atype`` under the rectangular layout that marker is what
    identifies a phantom atom.
    """
    destination = batch[field]
    promoted = np.full(destination.shape, _pad_fill_value(field), dtype=dtype)
    # The leading axis counts frames, except for a per-atom field of a ragged
    # batch, where it counts the atom rows those frames have filled.
    if field in layout.strides and layout.ragged:
        written = int(layout._offset[frames_written]) * layout.strides[field]
    else:
        written = frames_written
    promoted[:written] = destination[:written]
    batch[field] = promoted
    return promoted


def decode_lmdb_batch(
    transaction: lmdb.Transaction,
    original_keys: Sequence[int],
    frame_format: str,
    config: LmdbDecodeConfig,
    layout: BatchLayout | None = None,
) -> dict[str, Any]:
    """Decode LMDB records directly into preallocated contiguous arrays.

    The function keeps at most one temporary frame alive. It avoids the
    decode-copy, dtype-copy, Python frame-list, and final ``numpy.stack``
    sequence used by generic collation.

    Parameters
    ----------
    transaction : lmdb.Transaction
        Open read transaction on the LMDB environment.
    original_keys : Sequence[int]
        Integer LMDB frame keys in batch order.
    frame_format : str
        Format specification for integer LMDB frame keys.
    config : LmdbDecodeConfig
        Decoder state independent of the LMDB environment.
    layout : BatchLayout, optional
        Where each frame's per-atom rows belong. Defaults to a rectangular
        layout at the atom count of the first frame, which leaves a batch of
        uniform atom count untouched.

    Returns
    -------
    dict[str, Any]
        One collated batch of contiguous NumPy arrays. A ragged layout adds
        ``n_node``, the per-frame atom count its flat axis is read with.

    Notes
    -----
    The layout fixes the shape of every field of the result, so a chunked
    decode must pass each chunk the layout of its own frames, cut from the
    batch-wide one; :meth:`LmdbDataReader.batch_layout` resolves that once.

    A missing cell denotes a nonperiodic frame. A batch containing cells
    represents those frames with zero rows so geometry stays frame aligned.

    Frames need not expose the same optional fields. A field only some of
    them carry is left out of the batch, and the matching ``find_*`` flag
    reports it unavailable. Registered requirements have a complete column
    including their configured fills. Their mixed flags retain shape
    ``(nframes,)`` in sampler order, including repeated indices.
    """
    if not len(original_keys):
        raise ValueError("decode_lmdb_batch requires at least one frame key")

    batch: dict[str, Any] | None = None
    batch_size = len(original_keys)
    boxes = None
    field_counts: dict[str, int] = {}
    hessian = config.data_requirements.get("hessian")
    for row, original_key in enumerate(original_keys):
        key = format(int(original_key), frame_format).encode()
        raw = transaction.get(key)
        if raw is None:
            raise IndexError(f"Frame {original_key} not found in LMDB")
        frame = decode_lmdb_frame(
            raw,
            int(original_key),
            config,
            copy_arrays=False,
            derive=False,
            draw=(*layout.draw, layout.first_row + row)
            if layout is not None and layout.draw
            else (),
        )
        box = frame.pop("box", None)
        if box is not None:
            if boxes is None:
                boxes = np.zeros((batch_size, 9), dtype=box.dtype)
            boxes[row] = box
        frame_nloc = frame["coord"].shape[0]
        if layout is None:
            layout = BatchLayout.over(
                np.full(batch_size, frame_nloc, dtype=np.int64),
                per_atom_strides(frame, resolve_per_atom_keys(frame, config)),
                ragged=False,
            )
        if int(layout.n_node[row]) != frame_nloc:
            raise ValueError(
                f"the batch layout gives frame {original_key} "
                f"{int(layout.n_node[row])} atoms, but it holds {frame_nloc}"
            )
        if hessian is not None:
            if layout.ragged:
                raise ValueError("A full Hessian requires a rectangular atom axis")
            frame["hessian"] = (
                padded_hessian(
                    frame["hessian"],
                    frame["atype"] >= 0,
                    layout.width,
                    int(original_key),
                    config.dataset,
                ).reshape(-1)
                if frame["find_hessian"]
                else np.zeros(
                    (3 * layout.width) ** 2, dtype=_requirement_dtype(hessian)
                )
            )
        if batch is None:
            batch = _allocate_lmdb_batch(frame, batch_size, layout)
            field_counts = dict.fromkeys(frame, 1)
            continue

        for field, value in frame.items():
            field_counts[field] = field_counts.get(field, 0) + 1
            if field.startswith("find_"):
                # Uniform flags keep their scalar representation without a
                # per-frame allocation. The first change expands the prefix.
                flag = batch.get(field, 0.0)
                if isinstance(flag, np.ndarray) and flag.ndim:
                    flag[row] = value
                elif float(value) != float(flag):
                    flags = np.full(batch_size, flag, dtype=np.float32)
                    flags[row] = value
                    batch[field] = flags
                continue
            if field == "type" or value is None or field not in batch:
                continue
            if field == "fid":
                batch[field][row] = value
                continue
            destination = batch[field]
            array = np.asarray(value)
            stride = layout.strides.get(field)
            # A per-atom field may differ in its leading axis, which the layout
            # absorbs as long as the axis stays a whole number of atoms; every
            # remaining axis must match exactly.
            if stride is not None:
                lead_axes = 1 if layout.ragged else 2
                expected_tail: tuple[int, ...] = destination.shape[lead_axes:]
                actual_tail = array.shape[1:]
                if array.shape[0] != frame_nloc * stride:
                    raise ValueError(
                        f"LMDB field {field!r} spends {array.shape[0]} leading "
                        f"entries on {frame_nloc} atoms in frame {original_key}, "
                        f"against {stride} per atom in frame {original_keys[0]}"
                    )
            else:
                expected_tail = destination.shape[1:]
                actual_tail = array.shape
            if expected_tail != actual_tail:
                raise ValueError(
                    f"LMDB field {field!r} changes shape within one batch: "
                    f"expected {expected_tail}, got {actual_tail} "
                    f"for frame {original_key}"
                )
            if array.dtype != destination.dtype:
                result_dtype = np.result_type(destination.dtype, array.dtype)
                if result_dtype != destination.dtype:
                    destination = _promote_batch_field(
                        batch, field, layout, row, result_dtype
                    )
            if stride is not None:
                destination[layout.frame_index(row, field)] = array
            else:
                destination[row] = array

    assert batch is not None and layout is not None
    for field, count in field_counts.items():
        if count == batch_size:
            continue
        if field.startswith("find_"):
            batch[field] = np.float32(0.0)
        else:
            batch.pop(field, None)
    if config.frame_transform is None:
        # Transforms receive the original counts and may replace either table.
        # Without a transform, one histogram covers all frames in draw order.
        types = batch.get("atype")
        if types is None:
            types = np.empty((batch_size, 0), dtype=np.int64)
        counts = frame_type_counts(types, config.ntypes, layout.n_node, np.int64)
        batch["natoms"] = counts
        batch["real_natoms_vec"] = counts.copy()
    if boxes is not None:
        batch["box"] = boxes
    if layout.ragged:
        layout = layout.compact_nodes(batch)
        batch["n_node"] = layout.n_node
    for key, requirement in config.derived.items():
        _resolve_derived_batch(batch, key, requirement, config, layout)
    _finalize_find_flags(batch)
    batch["sid"] = np.asarray([0], dtype=np.int64)
    return batch


def _merge_find_flags(
    parts: list[dict[str, Any]], key: str, *, chunks: bool
) -> np.float32 | np.ndarray:
    """Join availability over frames or variable-length decoder chunks."""
    if any(key not in part for part in parts):
        # Unregistered, incomplete columns have no array to supervise.
        return np.float32(0.0)
    values = [part[key] for part in parts]
    if not chunks:
        return batch_find_flag(values)
    first = values[0]
    if np.isscalar(first) and all(
        np.isscalar(value) and value == first for value in values[1:]
    ):
        return np.float32(first)
    return batch_find_flag(
        np.concatenate(
            [
                np.broadcast_to(value, (len(part["fid"]),))
                for part, value in zip(parts, values, strict=True)
            ]
        )
    )


def _collate_boxes(
    batch: dict[str, Any], parts: list[dict[str, Any]], *, chunks: bool
) -> None:
    """Keep one cell per frame when any frame or worker chunk supplies cells."""
    boxes = [part.get("box") for part in parts]
    cell = next((box for box in boxes if box is not None), None)
    if cell is None:
        return
    xp = array_api_compat.array_namespace(cell)
    for index, box in enumerate(boxes):
        if box is None:
            shape = (len(parts[index]["fid"]), 9) if chunks else (9,)
            boxes[index] = xp.zeros(
                shape, dtype=cell.dtype, device=array_api_compat.device(cell)
            )
    batch["box"] = xp.concat(boxes, axis=0) if chunks else xp.stack(boxes)


def _prepare_model_box(batch: dict[str, Any]) -> None:
    """Resolve the single boundary condition used by a model's neighbor list."""
    boxes = batch.get("box")
    if boxes is None:
        return
    xp = array_api_compat.array_namespace(boxes)
    periodic = _periodic_cells(boxes)
    if xp.any(periodic != periodic[0]):
        raise ValueError(
            "LMDB batch mixes periodic and nonperiodic boundary conditions. "
            "Store periodic and nonperiodic systems separately."
        )
    if not periodic[0]:
        del batch["box"]


def _merge_lmdb_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate preallocated columns in the order of the sampler draw."""
    if not chunks:
        raise ValueError("cannot merge an empty LMDB chunk list")
    if len(chunks) == 1:
        return chunks[0]

    merged: dict[str, Any] = {}
    for key, value in chunks[0].items():
        if key.startswith("find_"):
            merged[key] = _merge_find_flags(chunks, key, chunks=True)
        elif key == "box":
            continue
        elif key == "sid" or value is None:
            merged[key] = value
        elif any(key not in chunk for chunk in chunks[1:]):
            continue
        elif key == "fid":
            merged[key] = [frame_id for chunk in chunks for frame_id in chunk[key]]
        else:
            merged[key] = np.concatenate([chunk[key] for chunk in chunks], axis=0)
    _collate_boxes(merged, chunks, chunks=True)
    _finalize_find_flags(merged, chunks)
    return merged


def _finalize_find_flags(
    batch: dict[str, Any], parts: Sequence[dict[str, Any]] = ()
) -> None:
    """Keep per-frame masks only for columns present in the assembled batch."""
    # Collation starts from the first part. Later parts may introduce flags
    # for columns that cannot be stacked across the entire batch.
    for part in parts[1:]:
        for key in part:
            if key.startswith("find_"):
                batch.setdefault(key, np.float32(0.0))
    # A source can store an explicit flag without the corresponding array.
    # Resolve availability after assembling all columns, including cells.
    for key in batch:
        if key.startswith("find_") and batch.get(key[5:]) is None:
            batch[key] = np.float32(0.0)


def _pad_atom_axis(xp: Any, array: Any, length: int, fill: int, device: Any) -> Any:
    """Widen one per-atom array's leading axis to ``length``."""
    if array.shape[0] == length:
        return array
    tail = xp.full(
        (length - array.shape[0], *array.shape[1:]),
        fill,
        dtype=array.dtype,
        device=device,
    )
    return xp.concat([array, tail], axis=0)


def collate_lmdb_frames(
    frames: list[dict[str, Any]],
    per_atom_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Stack a list of per-frame dicts into a single batch dict.

    Backend-agnostic via ``array_api_compat``: works for numpy, torch, jax,
    etc. The array library is inferred from the first frame's ``coord``.

    Conventions match :func:`deepmd.dpmodel.batch.normalize_batch`:
    ``fid`` is collected as a list, ``type`` is dropped in favor of
    ``atype``, and arrays are stacked along axis 0. For registered fields,
    a mixed ``find_*`` flag is a vector aligned with the frame axis. An
    unregistered field without a complete column is omitted.

    The model's neighbor list uses one boundary condition per batch.
    Nonperiodic frames carry no cell in model inputs.

    Parameters
    ----------
    frames : list[dict[str, Any]]
        Per-frame dicts to stack.
    per_atom_keys : frozenset[str], optional
        Fields whose leading axis is the atom axis. When the frames differ in
        atom count these are padded to the batch maximum, with ``atype``
        filled by :data:`PHANTOM_ATOM_TYPE` and the rest zeroed. Leave empty
        for uniform batches, where padding would be a no-op anyway. Resolve
        the set with :func:`resolve_per_atom_keys`.

    Returns
    -------
    dict[str, Any]
        One collated batch.
    """
    if not frames:
        raise ValueError("collate_lmdb_frames requires at least one frame")

    xp = array_api_compat.array_namespace(frames[0]["coord"])
    dev = array_api_compat.device(frames[0]["coord"])

    strides = per_atom_strides(frames[0], per_atom_keys) if per_atom_keys else {}
    pad_nloc = max(frame["coord"].shape[0] for frame in frames) if strides else 0

    out: dict[str, Any] = {}
    for key in frames[0]:
        if key.startswith("find_"):
            out[key] = _merge_find_flags(frames, key, chunks=False)
        elif key == "fid":
            out[key] = [f[key] for f in frames]
        elif key in {"type", "box"}:
            continue
        elif frames[0][key] is None:
            out[key] = None
        elif any(key not in frame for frame in frames):
            # A field only some frames carry cannot be stacked. Its ``find_``
            # flag is false by the same token, so the batch stays coherent
            # without it.
            continue
        elif key in strides:
            length = pad_nloc * strides[key]
            fill = _pad_fill_value(key)
            out[key] = xp.stack(
                [_pad_atom_axis(xp, f[key], length, fill, dev) for f in frames]
            )
        else:
            out[key] = xp.stack([f[key] for f in frames])
    _collate_boxes(out, frames, chunks=False)
    _prepare_model_box(out)
    _finalize_find_flags(out, frames)
    out["sid"] = xp.asarray([0], dtype=xp.int64, device=dev)
    return out
