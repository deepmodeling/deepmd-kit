# SPDX-License-Identifier: LGPL-3.0-or-later
"""Assemble and normalize model inputs and labels from sampled frames."""

from typing import (
    Any,
    Protocol,
    runtime_checkable,
)

import numpy as np

from deepmd.data.distance import (
    pair_margin_frame_mask,
    select_frames,
)
from deepmd.data.fields import (
    batch_find_flag,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_states,
)

# Keys that are metadata / not needed by models or loss functions.
_DROP_KEYS = {"default_mesh", "sid", "fid"}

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


def normalize_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw batch from :class:`DeepmdDataSystem` to canonical format.

    The following conversions are applied:

    * ``"type"`` is renamed to ``"atype"`` (int64).
    * ``"natoms_vec"`` (1-D) is tiled to 2-D ``[nframes, 2+ntypes]``
      and stored as ``"natoms"``.
    * Non-periodic ``default_mesh`` encodings set the canonical model input
      ``box`` to ``None``.
    * ``find_*`` flags are boolean scalars for uniform availability and
      boolean arrays with shape (nframes,) for partially labeled batches.
    * Metadata keys (``default_mesh``, ``sid``, ``fid``) are dropped.

    Frame conditions index the charge and multiplicity tables. Validating
    these indices in NumPy keeps the check out of the compiled forward,
    where an out-of-range row would reach an unguarded gather.

    Parameters
    ----------
    batch : dict[str, Any]
        Raw batch dict returned by ``DeepmdDataSystem.get_batch()``.

    Returns
    -------
    dict[str, Any]
        Normalized batch dict (new dict; the input is not mutated).
    """
    out: dict[str, Any] = {}
    default_mesh = batch.get("default_mesh")
    mesh_says_nonperiodic = default_mesh is not None and np.size(default_mesh) in (
        0,
        1,
    )

    for key, val in batch.items():
        if key in _DROP_KEYS:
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

    if mesh_says_nonperiodic and "box" in out:
        out["box"] = None

    if out.get("charge_spin") is not None and bool(out.get("find_charge_spin", True)):
        validate_charge_states(out["charge_spin"])

    return out


def normalize_training_batch(
    raw: dict[str, Any], *, filter_enabled: bool = False
) -> dict[str, Any] | None:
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
) -> dict[str, Any]:
    """Read the next nonempty batch after the configured pair-clearance filter.

    Frames holding an atom pair closer than the filter allows are dropped,
    partial batches retain every aligned frame and node field, and a batch
    left empty is replaced by the next one. The retry is local to the reader
    and involves no collective. Validation callers read their data directly
    and do not apply this filter.

    Parameters
    ----------
    data : Any
        Reader exposing ``get_batch`` and ``get_batch_pass_length``.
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
        If an enabled filter has no derived margins, or one reader pass yields
        no accepted frame.
    """
    discarded = 0
    while True:
        batch = normalize_training_batch(
            data.get_batch(), filter_enabled=filter_enabled
        )
        if batch is not None:
            return batch
        discarded += 1
        if discarded >= data.get_batch_pass_length():
            task = "" if task_key is None else f" of task {task_key!r}"
            raise RuntimeError(
                f"No training frame{task} keeps every atom "
                "pair beyond the frame-filter radius within "
                f"{discarded} consecutive batches; lower "
                "`training_data.min_pair_dist` or clean the dataset."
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
        Labels and find flags (energy, force, virial, find_*, natoms, …).
    """
    input_dict: dict[str, Any] = {}
    label_dict: dict[str, Any] = {}

    for key, val in batch.items():
        if _is_model_input(key, batch):
            # Unavailable conditions are placeholders. A resolved default
            # carries a true flag and remains part of the model input.
            if key in ("fparam", "charge_spin") and not batch.get(f"find_{key}", True):
                continue
            input_dict[key] = val
        else:
            label_dict[key] = val

    return input_dict, label_dict
