# SPDX-License-Identifier: LGPL-3.0-or-later
"""Assemble and normalize model inputs and labels from sampled frames."""

from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
    Protocol,
    runtime_checkable,
)

import numpy as np

from deepmd.data.distance import (
    pair_margin_frame_mask,
)
from deepmd.data.fields import (
    DataBatch,
    DataRequirementItem,
    batch_find_flag,
)
from deepmd.data.group import (
    iter_data_sources,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_states,
)
from deepmd.quantities import (
    Array,
    ObservedValues,
)
from deepmd.structures import (
    AtomicFrames,
)


def _indices(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    indices = np.asarray(values)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= 2**63)
    ):
        raise ValueError(f"{name} must contain nonnegative integer indices")
    return indices.astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True)
class FrameSelection:
    """Identify each draw by source occurrence, original frame and request order."""

    source_index: int | np.ndarray
    frame_indices: range | Sequence[int] | np.ndarray
    request_positions: np.ndarray | None = None

    def __post_init__(self) -> None:
        if isinstance(self.frame_indices, range):
            if self.frame_indices and not all(
                0 <= value < 2**63
                for value in (self.frame_indices[0], self.frame_indices[-1])
            ):
                raise ValueError(
                    "Frame indices must be nonnegative signed 64-bit integers"
                )
        else:
            object.__setattr__(
                self, "frame_indices", _indices(self.frame_indices, "frame_indices")
            )
        if isinstance(self.source_index, (int, np.integer)):
            if isinstance(self.source_index, bool) or self.source_index < 0:
                raise ValueError("source_index must be a nonnegative integer")
            object.__setattr__(self, "source_index", int(self.source_index))
        else:
            self._bind_indices("source_index")
        if self.request_positions is not None:
            self._bind_indices("request_positions")

    def _bind_indices(self, name: str) -> None:
        indices = _indices(getattr(self, name), name)
        if len(indices) != len(self):
            raise ValueError(f"Expected {len(self)} {name} entries, got {len(indices)}")
        object.__setattr__(self, name, indices)

    def __len__(self) -> int:
        return len(self.frame_indices)

    def describe(self, row: int, paths: Sequence[Path] = ()) -> str:
        """Locate a selected row in the original source order."""
        index = self.source_index
        if not isinstance(index, int):
            index = index[row]
        source = f"source {index}"
        if paths:
            source += f" ({paths[index]})"
        return f"{source}, frame {self.frame_indices[row]}"

    def take(self, rows: slice | np.ndarray) -> "FrameSelection":
        """Select draws while preserving their positions in the original request."""
        sources = self.source_index
        indices = self.frame_indices
        if isinstance(rows, slice):
            selected = np.asarray(range(len(self))[rows], dtype=np.int64)
        else:
            rows = np.asarray(rows)
            if rows.dtype == np.bool_:
                if rows.shape != (len(self),):
                    raise IndexError(f"Expected {len(self)} selection flags")
                rows = np.flatnonzero(rows)
            selected = _indices(rows, "rows")
            if (selected >= len(self)).any():
                raise IndexError(f"Selection index outside [0, {len(self)})")
        # A range may span an entire source. Only expand the requested draws.
        if isinstance(indices, range) and not isinstance(rows, slice):
            frames = indices.start + selected * indices.step
        else:
            frames = indices[rows]
        return FrameSelection(
            sources if isinstance(sources, int) else sources[rows],
            frames,
            selected
            if self.request_positions is None
            else self.request_positions[rows],
        )


@dataclass(frozen=True, slots=True)
class SampleBatch:
    """Selected frames and observations in the order requested by the caller."""

    selection: FrameSelection
    frames: AtomicFrames | None
    columns: Mapping[str, ObservedValues | None]
    eligible_frames: bool | Array = True
    source_slot_counts: Array | None = None

    def __post_init__(self) -> None:
        nframes = len(self.selection)
        if self.frames is not None and self.frames.nframes != nframes:
            raise ValueError(f"Expected {nframes} frames, got {self.frames.nframes}")
        if not isinstance(self.eligible_frames, bool) and (
            self.eligible_frames.shape != (nframes,)
            or str(self.eligible_frames.dtype) not in ("bool", "torch.bool")
        ):
            raise ValueError(f"Expected {nframes} boolean eligibility flags")
        if self.source_slot_counts is not None and self.source_slot_counts.shape != (
            nframes,
        ):
            raise ValueError(f"Expected {nframes} source slot counts")


# Selection metadata is independent of model inputs and references.
_SELECTION_KEYS = {"sid", "fid"}

# Keys that belong to model input (everything else is label).
# ``n_node`` is an input rather than a label: it states how a ragged batch's
# flat node axis divides into frames, which the model needs to read it at all.
_INPUT_KEYS = {
    "coord",
    "atype",
    "spin",
    "box",
    "fparam",
    "aparam",
    "charge_spin",
    "n_node",
}


def is_reserved_label(key: str) -> bool:
    """Return whether a frame label would replace an input or batch metadata."""
    return (
        key in _INPUT_KEYS
        or key in _SELECTION_KEYS
        or key
        in {
            "type",
            "natoms",
            "natoms_vec",
            "real_natoms_vec",
            "pair_margin",
            "numb_copy",
            "frame_mask",
        }
        or key.startswith("find_")
    )


# Frame observations may share names with structural fields, derived fields
# and Cartesian Hessians. Escaping the prefix itself keeps the mapping injective.
_LABEL_PREFIX = "label:"


def frame_label(name: str, width: int, *, must: bool = True) -> DataRequirementItem:
    """Bind one frame observation without changing the model's output name."""
    key = name
    if name in {"type", "pair_margin", "hessian"} or name.startswith(_LABEL_PREFIX):
        key = _LABEL_PREFIX + name
    if is_reserved_label(key):
        raise ValueError(
            f"Frame label {name!r} conflicts with a model input or batch metadata."
        )
    return DataRequirementItem(
        key, width, must=must, high_prec=True, source=name if name != key else None
    )


def restore_frame_labels(labels: dict[str, Any]) -> None:
    """Expose frame observations after type normalization and distance filtering."""
    for key in tuple(labels):
        if key.startswith(_LABEL_PREFIX):
            name = key.removeprefix(_LABEL_PREFIX)
            labels[name] = labels.pop(key)
            labels["find_" + name] = labels.pop("find_" + key)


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


def compact_hessian(
    hessian: np.ndarray,
    present: np.ndarray,
    frame_index: int,
    dataset: str,
) -> np.ndarray:
    """Read a Cartesian Hessian in real-atom order, removing stored padding."""
    h = np.asarray(hessian)
    d = 3 * int(present.sum())
    if h.size == d * d:
        return h.reshape(d, d)
    width = 3 * len(present)
    if h.size != width * width:
        raise ValueError(
            f"Invalid Hessian in frame {frame_index} of {dataset}: "
            f"expected a {d} by {d} matrix for the real atoms, got {h.shape}"
        )
    keep = np.repeat(present, 3)
    return h.reshape(width, width)[np.ix_(keep, keep)]


def padded_hessian(
    hessian: np.ndarray,
    present: np.ndarray,
    width: int,
    frame_index: int,
    dataset: str,
) -> np.ndarray:
    """Embed a frame's real Hessian into both Cartesian axes of its batch."""
    matrix = compact_hessian(hessian, present, frame_index, dataset)
    if matrix.shape[0] == 3 * width:
        return matrix
    padded = np.zeros((3 * width, 3 * width), dtype=matrix.dtype)
    indices = np.flatnonzero(np.repeat(present, 3))
    padded[np.ix_(indices, indices)] = matrix
    return padded


def _is_model_input(key: str, batch: dict[str, Any]) -> bool:
    # Readers retain the point axis only for a frame-major query grid.
    # A frame property named "grid" has shape (nframes, task_dim).
    if key == "grid":
        return batch[key].ndim == 3
    return key in _INPUT_KEYS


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
