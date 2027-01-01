# SPDX-License-Identifier: LGPL-3.0-or-later
"""Assemble training batches and align accepted frames with their labels."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Protocol,
    runtime_checkable,
)

import numpy as np

from deepmd.atomistic.charge_state import (
    check_charge_state_cast,
    validate_charge_states,
)
from deepmd.atomistic.pair_distance import (
    assign_pair_margin,
    pair_margin_frame_mask,
)
from deepmd.data.reading.batch import (
    DataBatch,
    FrameSelection,
    SampleBatch,
)
from deepmd.data.reading.columns import (
    cartesian_matrices,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
    batch_find_flag,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.sampling.delivery.fields import (
    _SELECTION_KEYS,
    _is_model_input,
    restore_frame_labels,
)
from deepmd.train.sampling.plan.group import (
    iter_data_sources,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Mapping,
    )

    from deepmd.atomistic.quantities import (
        ObservedValues,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.execution.geometry.batch import (
        PreparedGraph,
    )


class Batch(NamedTuple):
    inputs: dict[str, Any]
    labels: dict[str, Any]

    @property
    def frames(self) -> int:
        return self.inputs.get("n_node", self.inputs["atype"]).shape[0]

    def geometry(self, evaluate: Evaluator) -> PreparedGraph:
        """Use the training binding to prepare its own central neighborhood."""
        from deepmd.train.session.objective import (
            training_frames,
        )

        frames = training_frames(evaluate.model, **self.inputs)
        return evaluate.prepare_graph(frames)


def to_device(batch: dict[str, Any], *, asynchronous: bool = False) -> Batch:
    """Transfer a normalized batch, preserving integer types and optional inputs."""
    import torch

    device = default_device()
    input_dtype = get_xp_precision(torch, "default")
    inputs, labels = split_batch(batch)
    for fields in (inputs, labels):
        for key, value in fields.items():
            # Homogeneous availability is known on the host. A partial
            # selection travels with the labels as a Boolean frame vector.
            if isinstance(value, np.bool_):
                fields[key] = bool(value)
                continue
            if not isinstance(value, (np.ndarray, float)):
                continue
            tensor = torch.from_numpy(np.asarray(value))
            # Readers already resolve each label's precision. In particular,
            # total energies retain float64 with a float32 model interface.
            dtype = (
                input_dtype
                if fields is inputs and tensor.is_floating_point()
                else tensor.dtype
            )
            if asynchronous:
                tensor = tensor.pin_memory()
            fields[key] = tensor.to(device, dtype=dtype, non_blocking=True)
    return Batch(inputs, labels)


@runtime_checkable
class Prefetchable(Protocol):
    """A source with one deterministic batch available to a single consumer.

    A background read must finish before the consumer accesses the source.
    Repeated peeks leave the cursor and random state unchanged. The next
    regular read returns that batch and commits its position exactly once.
    """

    def peek_batch(self) -> dict[str, Any] | None:
        """Decode the queued draw, or return None when speculation is unsafe."""
        ...

    def get_batch(self) -> dict[str, Any]:
        """Consume one batch, reusing a queued decode when present."""
        ...


def _frame_flags(
    batch: dict[str, Any], key: str, values: np.ndarray
) -> np.ndarray | np.bool_:
    """Check per-frame label availability before training."""
    nframes = batch["n_node" if "n_node" in batch else "coord"].shape[0]
    if values.shape != (nframes,):
        raise ValueError(
            f"{key} must be scalar or have shape ({nframes},), got {values.shape}"
        )
    field = key.removeprefix("find_")
    if field in batch and _is_model_input(field, batch):
        flag = batch_find_flag(values)
        if flag.ndim:
            raise ValueError(
                f"Model input {field!r} must be supplied or defaulted "
                "for every frame in the batch"
            )
        return flag > 0.5
    return values > 0.5


def normalize_batch(batch: dict[str, Any]) -> DataBatch:
    """Normalize a raw batch from :class:`DeepmdDataSystem` to canonical format.

    The following conversions are applied:

    * ``"type"`` is renamed to ``"atype"`` (int64).
    * ``"natoms_vec"`` (1-D) is tiled to 2-D ``[nframes, 2+ntypes]``
      and stored as ``"natoms"``.
    * ``find_*`` flags are boolean scalars for uniform availability and
      boolean arrays with shape (nframes,) for partially labeled batches.
    * Source and original frame indices are retained in ``selection``.

    Frame conditions index the charge and multiplicity tables. Validating
    these indices in NumPy keeps the check out of the compiled forward,
    where an out-of-range row would reach an unguarded gather.

    Parameters
    ----------
    batch : dict[str, Any]
        Raw batch dict returned by ``DeepmdDataSystem.get_batch()``.

    Returns
    -------
    DataBatch
        Normalized fields with any source metadata kept outside the columns.
    """
    selection = getattr(batch, "selection", None)
    if "fid" in batch:
        selection = FrameSelection(batch.get("sid", 0), batch["fid"])
    out = DataBatch({}, selection=selection)
    for key, val in batch.items():
        if key in _SELECTION_KEYS:
            continue

        if key == "type":
            out["atype"] = val.astype(np.int64)
        elif key.startswith("find_"):
            if isinstance(val, np.ndarray) and val.ndim:
                out[key] = _frame_flags(batch, key, val)
            else:
                out[key] = np.bool_(float(val) > 0.5)
        elif key == "natoms_vec":
            nv = val
            if nv.ndim == 1 and "coord" in batch:
                nframes = batch["n_node" if "n_node" in batch else "coord"].shape[0]
                nv = np.tile(nv, (nframes, 1))
            out["natoms"] = nv
        else:
            out[key] = val

    if out.get("charge_spin") is not None and bool(out.get("find_charge_spin", True)):
        nframes = batch["n_node" if "n_node" in batch else "coord"].shape[0]
        out["charge_spin"] = validate_charge_states(out["charge_spin"], nframes=nframes)

    return out


def select_frames(
    batch: dict[str, Any],
    frame_mask: np.ndarray,
    *,
    per_atom_strides: Mapping[str, int] | None = None,
) -> DataBatch:
    """Keep the masked frames of a normalized NumPy batch.

    A rectangular batch leads every per-frame and per-atom array with the
    frame axis. A ragged batch, which carries `n_node`, leads its per-frame
    arrays with the frame axis as well but concatenates its per-atom arrays
    frame by frame on one flat node axis, with a whole number of rows per atom;
    those are sliced by the node mask that the frame mask expands to.

    Parameters
    ----------
    batch : dict[str, Any]
        Normalized NumPy batch, rectangular or ragged.
    frame_mask : np.ndarray
        Boolean mask with shape (nframes,).
    per_atom_strides : Mapping[str, int] | None
        Rows per atom of every flat node field in a ragged batch. An empty
        frame can make the frame and node axes equal in length even when
        their masks differ, so their lengths cannot identify the layout.

    Returns
    -------
    DataBatch
        Batch in which every array on the frame axis or on the flat node
        axis is sliced; all other entries pass through.
    """
    node_masks = {}
    if "n_node" in batch:
        if per_atom_strides is None:
            raise ValueError("Filtering a ragged batch requires per-atom field strides")
        node_masks[1] = np.repeat(frame_mask, batch["n_node"])
        for stride in set(per_atom_strides.values()) - {1}:
            node_masks[stride] = np.repeat(node_masks[1], stride)

    selection = getattr(batch, "selection", None)
    selected = DataBatch(
        {}, selection=selection.take(frame_mask) if selection is not None else None
    )
    for key, value in batch.items():
        if not isinstance(value, np.ndarray) or value.ndim == 0:
            selected[key] = value
        elif key.startswith("find_"):
            selected[key] = batch_find_flag(value[frame_mask]) > 0.5
        elif per_atom_strides is not None and key in per_atom_strides:
            selected[key] = value[node_masks[per_atom_strides[key]]]
        else:
            selected[key] = value[frame_mask]
    return selected


def normalize_training_batch(
    raw: dict[str, Any], *, filter_enabled: bool = False
) -> DataBatch | None:
    """Apply the source's pair filter and return None if no frame survives.

    Statistical sampling and training share the per-batch decision. Their
    callers decide whether to retry a single read, skip a sample or discard
    an entire group of device batches.
    """
    batch = normalize_batch(raw)
    enabled = getattr(raw, "pair_filter_enabled", None)
    mask = pair_margin_frame_mask(batch, filter_enabled if enabled is None else enabled)
    if mask is None or mask.all():
        return batch
    if not mask.any():
        return None
    return select_frames(
        batch, mask, per_atom_strides=getattr(raw, "per_atom_strides", None)
    )


def next_training_batch(
    data: Any, *, filter_enabled: bool = False, task_key: str | None = None
) -> DataBatch:
    """Read the next nonempty batch after the configured pair-clearance filter.

    Frames holding an atom pair closer than the filter allows are dropped,
    partial batches retain every aligned frame and node field, and a batch
    left empty is replaced by the next one. The retry is local to the reader
    and involves no collective. Validation callers read their data directly
    and do not apply this filter.

    Parameters
    ----------
    data : Any
        Reader with batch, pass-length and frame eligibility queries.
    filter_enabled : bool
        Whether the reader carries the derived pair-margin requirement of a
        ``training_data.min_pair_dist`` filter. A grouped reader overrides it
        per batch through ``pair_filter_enabled``.
    task_key : str
        Task identifier used in failure diagnostics.

    Returns
    -------
    dict[str, Any]
        Normalized batch containing at least one accepted frame.

    Raises
    ------
    RuntimeError
        If an enabled filter has no derived margins, or no eligible frame
        exists in the sampled sources.
    """
    discarded = 0
    check_after = 0
    while True:
        batch = normalize_training_batch(
            data.get_batch(), filter_enabled=filter_enabled
        )
        if batch is not None:
            return batch
        discarded += 1
        if discarded == 1:
            check_after = data.get_batch_pass_length()
        # A random draw can revisit a rejected source. Check coverage once
        # without changing the training order or its random state.
        if discarded == check_after and not data.has_eligible_frame():
            task = "" if task_key is None else f" for task {task_key!r}"
            sources = ", ".join(
                path.path
                for source in iter_data_sources(data)
                for path in source.iter_source_paths()
            )
            raise RuntimeError(
                f"No frames passed the minimum pair distance filter{task} in "
                f"{discarded} consecutive batches. Lower training_data.min_pair_dist "
                f"or check the configured sources: {sources}."
            )


def split_batch(
    batch: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a normalized batch into input and label dicts.

    Parameters
    ----------
    batch : dict[str, Any]
        Normalized batch (output of :func:`normalize_batch`).

    Returns
    -------
    input_dict : dict[str, Any]
        Model inputs, including atomic coordinates and any grid query points.
    label_dict : dict[str, Any]
        Labels and find flags with the source selection outside the columns.
    """
    input_dict: dict[str, Any] = {}
    label_dict = DataBatch({}, selection=getattr(batch, "selection", None))

    for key, val in batch.items():
        if _is_model_input(key, batch):
            # Unavailable conditions are placeholders. A resolved default
            # carries a true flag and remains part of the model input.
            if key in ("fparam", "charge_spin") and not batch.get(f"find_{key}", True):
                continue
            input_dict[key] = val
        elif key not in ("numb_copy", "find_numb_copy"):
            label_dict[key] = val

    restore_frame_labels(label_dict)
    return input_dict, label_dict


def _field_values(
    key: str,
    field: DataRequirementItem,
    observation: ObservedValues | None,
    types: np.ndarray,
    order: np.ndarray | None,
    selection: FrameSelection,
    source: str,
) -> tuple[np.ndarray, np.float32 | np.ndarray]:
    """Materialize one declared field with its own default and availability."""
    size = len(selection)
    dtype = field.resolved_dtype
    if observation is None:
        if field.must:
            raise ValueError(
                f"Missing required field {key!r} in frame {selection.frame_indices[0]} of {source}"
            )
        if field.special_shape == "frame_major":
            return np.empty((size, 0, field.ndof), dtype=dtype), np.float32(0)
        if field.special_shape == "hessian":
            shape = (size, (3 * types.shape[1]) ** 2)
        else:
            shape = (
                (size, types.shape[1], field.ndof)
                if field.atomic
                else (size, field.ndof)
            )
        values = np.full(shape, field.default, dtype=dtype)
        present = np.float32(field.source_policy == "default")
    else:
        if field.special_shape == "hessian":
            values, flags = cartesian_matrices(
                observation, types, order, selection, source, dtype
            )
        else:
            values = observation.values
            if key == "charge_spin":
                check_charge_state_cast(values, dtype)
            values = values.astype(dtype, copy=False)
            flags = observation.frame_present
            if observation.row_present is not None:
                flags = observation.row_present.any(axis=1)
        present = np.float32(1)
        if flags is not None and not flags.all():
            if field.must:
                row = int(np.flatnonzero(~flags)[0])
                raise ValueError(
                    f"Missing required field {key!r} in frame {selection.frame_indices[row]} of {source}"
                )
            if field.source_policy != "default":
                present = batch_find_flag(flags)
            if np.any(field.default):
                values = values.copy()
                values[~flags] = field.default
    if field.atomic:
        if order is not None:
            values = np.take(values, order, axis=1)
        if field.compact:
            source_types = types if order is None else np.take(types, order, axis=1)
            keep = np.isin(source_types, field.type_sel)
            counts = keep.sum(axis=1)
            if np.any(counts != counts[0]):
                raise ValueError(
                    f"Compact labels in {source} require equal selected counts"
                )
            values = values[keep]
    if field.special_shape != "frame_major":
        values = values.reshape(size, -1)
    if field.repeat != 1:
        values = np.repeat(values, field.repeat, axis=-1)
    return values, present


def project_batch(
    sample: SampleBatch,
    requirements: dict[str, DataRequirementItem],
    order: np.ndarray | None,
    source: str,
    *,
    include_missing: bool,
) -> dict[str, Any]:
    """Place physical quantities on the rectangular axes used by training."""
    frames = sample.frames
    size = len(sample.selection)
    types = frames.atom_types
    coord = frames.positions
    sorted_types = types
    if order is not None:
        coord = np.take(coord, order, axis=1)
        sorted_types = np.take(types, order, axis=1)
    coord = coord.astype(requirements["coord"].resolved_dtype, copy=False)
    box_dtype = requirements["box"].resolved_dtype
    box = (
        np.zeros((size, 9), dtype=box_dtype)
        if frames.cell is None
        else frames.cell.reshape(size, 9).astype(box_dtype, copy=False)
    )
    data = {
        "type": sorted_types.astype(np.int32, copy=False),
        "coord": coord.reshape(size, -1),
        "box": box,
        "find_coord": np.float32(1),
        "find_box": np.float32(frames.cell is not None),
    }
    # A source frame has the same margin on every draw, independently of
    # the model's coordinate precision and the order of cached rows.
    if "pair_margin" in requirements:
        assign_pair_margin(
            data,
            requirements["pair_margin"],
            coord=frames.positions,
            types=types,
            boxes=frames.cell,
        )
    if sample.eligible_frames is not True:
        data["frame_mask"] = sample.eligible_frames
    for key, field in requirements.items():
        if key in {"coord", "box"} or field.source_policy == "derived":
            continue
        name = field.source or key
        value = sample.columns.get(name, frames.conditions.get(name))
        if not include_missing and field.special_shape == "hessian" and value is None:
            data["find_" + key] = np.float32(0)
            continue
        data[key], data["find_" + key] = _field_values(
            key, field, value, types, order, sample.selection, source
        )
    return data


def _merged_column(
    value: np.ndarray,
    nframes: int,
    key: str,
    field: DataRequirementItem | None,
    pad_atoms: int | None,
) -> np.ndarray:
    """Allocate a destination with neutral padding for unavailable entries."""
    if key == "frame_mask":
        # Systems without an eligibility column contribute every drawn frame.
        return np.ones(nframes, dtype=bool)
    if key.startswith("find_"):
        return np.empty(nframes, dtype=np.float32)
    if field is not None and field.special_shape == "frame_major":
        return np.full((nframes, *value.shape[1:]), field.default, dtype=value.dtype)
    if pad_atoms is not None:
        if key == "type":
            return np.full((nframes, pad_atoms), -1, dtype=value.dtype)
        if field is not None and field.special_shape == "hessian":
            return np.zeros((nframes, (3 * pad_atoms) ** 2), dtype=value.dtype)
        if field is not None and field.atomic and not field.compact:
            width = pad_atoms * field.ndof * field.repeat
            return np.zeros((nframes, width), dtype=value.dtype)
    return np.empty((nframes, *value.shape[1:]), dtype=value.dtype)


def assemble_rows(
    parts: Iterable[tuple[np.ndarray, dict[str, Any]]],
    nframes: int,
    fields: dict[str, DataRequirementItem],
    *,
    pad_atoms: int | None = None,
) -> dict[str, Any]:
    """Scatter set-local batches back into sample order.

    A mixed-system batch pads atom axes to a common width. For a Cartesian
    Hessian both axes refer to atoms, so each square block is embedded in
    the upper left corner of the padded matrix.
    """
    batch: dict[str, Any] = {}
    for positions, data in parts:
        for key, value in data.items():
            field = fields.get(key)
            special = field.special_shape if field is not None else None
            # The first labelled set determines a missing grid's extent.
            if key not in batch or (special == "frame_major" and not batch[key].size):
                batch[key] = _merged_column(value, nframes, key, field, pad_atoms)
            dest = batch[key]
            if special == "frame_major" and not value.size:
                continue
            # Compact labels follow the selected subsequence, independent of
            # the number of unselected atoms or padding slots in each frame.
            fixed_width = special == "frame_major" or (
                field is not None and field.compact
            )
            if fixed_width and dest.shape[1:] != value.shape[1:]:
                raise ValueError(
                    f"The data {key} has inconsistent extents "
                    f"{dest.shape[1:]} and {value.shape[1:]}"
                )
            if pad_atoms is not None and special == "hessian":
                width = 3 * pad_atoms
                size = 3 * data["type"].shape[1]
                square = dest.reshape(nframes, width, width)
                square[positions, :size, :size] = value.reshape(-1, size, size)
            elif pad_atoms is not None and (
                key == "type" or (field is not None and field.atomic)
            ):
                dest[positions, : value.shape[1]] = value
            else:
                dest[positions] = value
    for key, values in batch.items():
        if key.startswith("find_"):
            batch[key] = batch_find_flag(values)
    return batch
