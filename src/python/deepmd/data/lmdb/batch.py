# SPDX-License-Identifier: LGPL-3.0-or-later
"""Preallocated LMDB batch decoding and array collation."""

from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

import lmdb
import numpy as np

from deepmd.data.distance import (
    assign_pair_margin,
)
from deepmd.data.fields import (
    DataRequirementItem,
    batch_find_flag,
    frame_type_counts,
)

from .fields import (
    LmdbDecodeConfig,
    _batch_hessian,
    _periodic_cells,
    decode_lmdb_frame,
    require_geometry,
    validate_cells,
)
from .layout import (
    BatchLayout,
    _pad_fill_value,
)
from .storage import (
    _read_frame,
)


def _assign_pair_margin(
    batch: dict[str, Any],
    requirement: DataRequirementItem,
    layout: BatchLayout,
) -> None:
    """Apply the LMDB cell convention before computing the batch margin."""
    # The distance scan recognizes exact zero cells. Apply the reader's
    # tolerance without changing the source cells exposed in the batch.
    boxes = batch.get("box")
    if boxes is not None:
        periodic = _periodic_cells(boxes)
        if not periodic.all():
            boxes = np.where(periodic[:, None], boxes, 0.0) if periodic.any() else None
    assign_pair_margin(
        batch,
        requirement,
        coord=batch.get("coord"),
        types=batch.get("atype"),
        boxes=boxes,
        n_node=layout.n_node if layout.ragged else None,
    )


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
            destination[layout.frame_index(0, key, array.shape, frame["fid"])] = array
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
    written = layout.prefix_length(field, frames_written)
    promoted[:written] = destination[:written]
    batch[field] = promoted
    return promoted


def decode_lmdb_batch(
    transaction: lmdb.Transaction,
    original_keys: Sequence[int],
    frame_format: str,
    config: LmdbDecodeConfig,
    layout: BatchLayout,
) -> dict[str, Any]:
    """Decode LMDB records directly into preallocated contiguous arrays.

    Records are decoded in sampler order and written into their batch layout.
    Mixed source dtypes may require a wider destination.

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
    layout : BatchLayout
        Batch-wide field strides and width with this chunk's frame counts.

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
    A missing frame mask denotes a valid frame.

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
    boxes = frame_mask = None
    field_counts: dict[str, int] = {}
    if config.hessians and layout.ragged:
        raise ValueError("A full Hessian requires a rectangular atom axis")
    for row, original_key in enumerate(original_keys):
        raw = _read_frame(
            transaction,
            int(original_key),
            frame_format,
            dataset=config.dataset,
        )
        frame = decode_lmdb_frame(
            raw,
            int(original_key),
            config,
            copy_arrays=False,
            # A transform may perturb coordinates or replace element indices.
            # Measure the source geometry before applying it. Untransformed
            # batches share one vectorized distance scan below.
            derive=config.frame_transform is not None,
            draw=(*layout.draw, layout.first_row + row) if layout.draw else (),
        )
        require_geometry(frame, int(original_key), config)
        box = frame.pop("box", None)
        if box is not None:
            if boxes is None:
                boxes = np.zeros((batch_size, 9), dtype=box.dtype)
            boxes[row] = box
        if "frame_mask" in frame:
            if frame_mask is None:
                frame_mask = np.ones(batch_size, dtype=np.bool_)
            frame_mask[row] = frame.pop("frame_mask")
        frame_nloc = frame["coord"].shape[0]
        if int(layout.n_node[row]) != frame_nloc:
            raise ValueError(
                f"the batch layout gives frame {original_key} "
                f"{int(layout.n_node[row])} atoms, but it holds {frame_nloc}"
            )
        for field in config.hessians:
            frame[field] = _batch_hessian(frame, field, layout.width, config)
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
            if field in layout.strides:
                lead_axes = 1 if layout.ragged else 2
                expected_tail: tuple[int, ...] = destination.shape[lead_axes:]
                actual_tail = array.shape[1:]
                index = layout.frame_index(row, field, array.shape, original_key)
            else:
                expected_tail = destination.shape[1:]
                actual_tail = array.shape
                index = row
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
            destination[index] = array

    assert batch is not None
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
        counts = frame_type_counts(
            batch["atype"], config.ntypes, layout.n_node, np.int64
        )
        batch["natoms"] = counts
        batch["real_natoms_vec"] = counts.copy()
    if boxes is not None:
        if config.frame_transform is None:
            validate_cells(boxes, original_keys, config)
        batch["box"] = boxes
    if frame_mask is not None:
        batch["frame_mask"] = frame_mask
    if layout.ragged:
        layout = layout.compact_nodes(batch)
        batch["n_node"] = layout.n_node
    if config.pair_margin is not None and config.frame_transform is None:
        _assign_pair_margin(batch, config.pair_margin, layout)
        config.project_geometry(batch)
    _finalize_find_flags(batch)
    batch["sid"] = config.source_index
    return batch


def _merge_find_flags(parts: list[dict[str, Any]], key: str) -> np.float32 | np.ndarray:
    """Join availability over variable-length decoder chunks."""
    if any(key not in part for part in parts):
        # Unregistered, incomplete columns have no array to supervise.
        return np.float32(0.0)
    values = [part[key] for part in parts]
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


def _collate_frame_column(
    batch: dict[str, Any], parts: list[dict[str, Any]], key: str, default: bool | int
) -> None:
    """Fill missing structural rows only when some chunk supplied the column."""
    arrays = [part.get(key) for part in parts]
    first = next((value for value in arrays if value is not None), None)
    if first is None:
        return
    for index, value in enumerate(arrays):
        if value is None:
            shape = (len(parts[index]["fid"]), *first.shape[1:])
            arrays[index] = np.full(shape, default, dtype=first.dtype)
    batch[key] = np.concatenate(arrays, axis=0)


def _prepare_model_box(batch: dict[str, Any]) -> None:
    """Resolve the single boundary condition used by a model's neighbor list."""
    boxes = batch.get("box")
    if boxes is None:
        return
    periodic = _periodic_cells(boxes)
    if np.any(periodic != periodic[0]):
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
            merged[key] = _merge_find_flags(chunks, key)
        elif key in ("box", "frame_mask"):
            continue
        elif key == "sid" or value is None:
            merged[key] = value
        elif any(key not in chunk for chunk in chunks[1:]):
            continue
        elif key == "fid":
            merged[key] = [frame_id for chunk in chunks for frame_id in chunk[key]]
        else:
            arrays = [chunk[key] for chunk in chunks]
            if any(array.shape[1:] != arrays[0].shape[1:] for array in arrays[1:]):
                frames = [frame for chunk in chunks for frame in chunk["fid"]]
                raise ValueError(
                    f"LMDB field {key!r} changes shape across chunks for frames {frames}."
                )
            merged[key] = np.concatenate(arrays, axis=0)
    _collate_frame_column(merged, chunks, "box", 0)
    _collate_frame_column(merged, chunks, "frame_mask", True)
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
