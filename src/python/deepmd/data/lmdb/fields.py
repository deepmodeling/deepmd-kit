# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame decoding, type remapping and field requirements."""

import math
from collections.abc import (
    Callable,
)
from copy import (
    copy,
)
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    Any,
)

import msgpack
import numpy as np

from deepmd.data.batch import (
    padded_hessian,
)
from deepmd.data.distance import (
    compute_min_pair_margin_single,
    requirement_half_thresholds,
)
from deepmd.data.fields import (
    DataRequirementItem,
    SampledFrameTransform,
    atomic_source_names,
    canonical_data_key,
    expand_atomic_labels,
    frame_major_extent,
    frame_type_counts,
    validate_atom_types,
)
from deepmd.dpmodel.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)

from .storage import (
    _decode_value,
    _is_encoded_array,
)

# LMDB key → DeePMD convention
_KEY_REMAP = {
    "coords": "coord",
    "cells": "box",
    "energies": "energy",
    "forces": "force",
    "atom_types": "atype",
    "virials": "virial",
}

# Fields whose leading axis is the atom axis, and which a mixed-nloc batch must
# therefore pad to the batch-wide atom count. Membership cannot be inferred
# from array shapes: a frame with ``nloc == 9`` makes ``virial`` (shape ``(9,)``)
# indistinguishable from a per-atom field, and ``nloc == 2`` does the same for
# a two-component ``fparam``. The registered data requirements carry the
# authoritative ``atomic`` flag. These fields have one row per atom even
# when no requirement names them.
_PER_ATOM_KEYS = frozenset({"coord", "atype", "aparam", "force", "spin", "atom_ener"})

# Frame-level fields that a decoded frame may carry without a registered
# requirement. They anchor the shape-based fallback below, which classifies any
# remaining unrecognized field by comparing its leading axis to the frame's
# atom count.
_FRAME_LEVEL_KEYS = frozenset(
    {
        "box",
        "energy",
        "virial",
        "fparam",
        "charge_spin",
        "frame_mask",
        "natoms",
        "real_natoms_vec",
        "pair_margin",
    }
)

_STRUCTURAL_KEYS = frozenset(
    {"coord", "box", "atype", "natoms", "real_natoms_vec", "fid"}
)

_RECORD_METADATA = frozenset({"atom_numbs", "atom_names", "orig", "default_mesh"})

_MODEL_CONDITIONS = ("fparam", "aparam", "spin", "charge_spin")
_STANDARD_LABELS = frozenset({"energy", "force", "virial"})

# Standard source fields retain their axes even for a reader without a task.
# A stored frame can include a singleton frame axis or omit a scalar axis.
_SOURCE_SHAPES = {
    "coord": (-1, 3),
    "energy": (1,),
    "force": (-1, 3),
    "virial": (9,),
    "atom_ener": (-1, 1),
    "fparam": (-1,),
    "charge_spin": (2,),
}


def _remap_keys(frame: dict[str, Any]) -> dict[str, Any]:
    """Remap LMDB key names to the canonical in-memory DeePMD convention."""
    return {
        _KEY_REMAP.get(key) or canonical_data_key(key): value
        for key, value in frame.items()
    }


@dataclass
class LmdbDecodeConfig:
    """Serializable state required to decode one LMDB frame.

    The configuration deliberately excludes the LMDB environment and the
    dataset-wide index tables. It can therefore be sent to worker processes
    without duplicating the potentially very large metadata owned by
    :class:`LmdbDataReader`.

    Parameters
    ----------
    ntypes
        Number of model atom types.
    natoms
        Fallback atom count for records without ``atom_types``.
    type_remap
        Optional LMDB-type to model-type lookup table. Negative entries denote
        unsupported elements, rejected only when referenced by a real atom.
    data_requirements
        Registered data requirements keyed by field name.
    dataset
        Dataset identifier used in frame-level diagnostics.
    type_map
        Names of the model types, quoted in diagnostics of source types the
        model does not define.
    frame_transform
        Optional callable applied to every decoded frame, as
        ``transform(frame, frame_index)``. Self-supervised objectives corrupt
        their inputs and derive their labels here, before the model runs.
        Sampled transforms also receive the dataset name and draw key.
    lmdb_type_map
        Source element symbols used to identify unsupported atom types in
        frame-level diagnostics.
    select_fields
        Whether a registered task consumes only standard and declared fields.
        Readers without a task retain the full record.
    """

    ntypes: int
    natoms: int
    type_remap: np.ndarray | None
    data_requirements: dict[str, DataRequirementItem]
    dataset: str = "<unknown LMDB>"
    type_map: list[str] | None = None
    frame_transform: Callable[[dict[str, Any], int], dict[str, Any]] | None = None
    lmdb_type_map: list[str] | None = None
    select_fields: bool = False

    def __post_init__(self) -> None:
        items = list(self.data_requirements.values())
        self.data_requirements = {}
        self.add_data_requirements(items)

    def add_data_requirements(self, items: list[DataRequirementItem]) -> None:
        """Bind training and validation to the same in-memory column names."""
        for item in items:
            key = canonical_data_key(item.key, atomic=item.atomic)
            self.data_requirements[key] = item
        self._resolve_source_layouts()

    def for_validation(
        self, requirements: list[DataRequirementItem] | None = None
    ) -> "LmdbDecodeConfig":
        """Bind validation to its own model fields and replayable transform."""
        transform = self.frame_transform
        fields = self.data_requirements
        if requirements is not None:
            fields = {item.key: item for item in requirements}
        decoder = replace(
            self,
            data_requirements=fields,
            frame_transform=copy(transform)
            if isinstance(transform, SampledFrameTransform)
            else None,
        )
        if requirements is not None:
            # Evaluation does not fit biases from alternative label columns.
            decoder.select_fields = True
            decoder.batch_fields -= decoder.optional_labels
        return decoder

    def _resolve_source_layouts(self) -> None:
        """Resolve fixed-width columns once, leaving the frame's atom count open."""
        self.source_names = _KEY_REMAP.copy()
        for source, target in atomic_source_names(self.data_requirements).items():
            self.source_names[source] = target
            self.source_names[f"find_{source}"] = f"find_{target}"
        # Statistics may consume either the global or the atomic label. The
        # axis of each optional column is independent of its presence on disk.
        labels = _STANDARD_LABELS | {
            key.removeprefix("atom_") for key in self.data_requirements
        }.difference(_MODEL_CONDITIONS)
        atomic_labels = {f"atom_{key}" for key in labels}
        self.optional_labels = (labels | atomic_labels).difference(
            self.data_requirements
        )
        self.batch_fields = (
            _STRUCTURAL_KEYS
            | {"frame_mask"}
            | self.optional_labels
            | self.data_requirements.keys()
        )
        self.atom_strides = dict.fromkeys(_PER_ATOM_KEYS | atomic_labels, 1)
        shapes = _SOURCE_SHAPES.copy()
        self.expanded_types = {}
        self.frame_major = {}
        self.hessians = {}
        self.pair_margin = self.data_requirements.get("pair_margin")
        for key, requirement in self.data_requirements.items():
            policy = requirement.source_policy
            repeat = requirement.repeat
            if requirement.atomic:
                selected = requirement.type_sel
                if selected is not None and requirement.output_natoms_for_type_sel:
                    self.expanded_types[key] = selected
                # Repeated components occupy one flattened atom-major axis.
                self.atom_strides[key] = 1 if repeat == 1 else repeat * requirement.ndof
            else:
                self.atom_strides.pop(key, None)
            special_shape = requirement.special_shape
            if special_shape == "frame_major":
                self.frame_major[key] = requirement
            elif special_shape == "hessian":
                self.hessians[key] = requirement
            if key in {"atype", "box"} or special_shape or policy == "derived":
                shapes.pop(key, None)
            else:
                shapes[key] = _field_shape(requirement, -1)
        self.source_layouts = {
            key: (shape, _resolve_frame_dtype(self, key))
            for key, shape in shapes.items()
        }


def _field_shape(requirement: DataRequirementItem, natoms: int) -> tuple[int, ...]:
    """Use the same component axes for stored and defaulted fields."""
    ndof = requirement.ndof
    return (natoms, ndof) if requirement.atomic else (ndof,)


def _resolve_frame_dtype(config: LmdbDecodeConfig, key: str) -> np.dtype:
    """Resolve one decoded field's output dtype."""
    requirement = config.data_requirements.get(key)
    if requirement is not None:
        return requirement.resolved_dtype
    # Explicit requirements override the default precision for energy.
    if key == "energy":
        return np.dtype(GLOBAL_ENER_FLOAT_PRECISION)
    return np.dtype(GLOBAL_NP_FLOAT_PRECISION)


def _frame_source_available(frame: dict[str, Any], key: str) -> bool:
    """Resolve one frame's explicit or inferred source availability."""
    value = frame.get(key)
    source_present = _is_encoded_array(value) or isinstance(
        value, (np.ndarray, np.generic, int, float, bool)
    )
    find_key = f"find_{key}"
    if find_key in frame:
        return source_present and bool(
            float(np.asarray(_decode_value(frame[find_key])).item())
        )
    return source_present


def _raise_if_mandatory_unavailable(
    frame: dict[str, Any],
    key: str,
    requirement: DataRequirementItem,
    *,
    dataset: str,
    frame_index: int,
) -> None:
    """Reject unavailable mandatory data at the shared frame boundary."""
    if not requirement.must:
        return
    find_key = f"find_{key}"
    if find_key in frame:
        find_value = float(np.asarray(_decode_value(frame[find_key])).item())
        reason = (
            f"explicit {find_key}=0"
            if find_value == 0.0
            else f"field is absent or invalid despite {find_key}={find_value:g}"
        )
    else:
        reason = "field is absent or invalid"
    raise RuntimeError(
        f"Required LMDB field {key!r} is unavailable in frame {frame_index} "
        f"of {dataset}: {reason}."
    )


def _assign_frame_margin(
    frame: dict[str, Any],
    requirement: DataRequirementItem,
    config: LmdbDecodeConfig,
) -> None:
    """Compute the minimum pair margin for one directly requested frame."""
    key = requirement.key
    coord = frame.get("coord")
    atype = frame.get("atype")
    if not isinstance(coord, np.ndarray) or not isinstance(atype, np.ndarray):
        frame.pop(key, None)
        frame[f"find_{key}"] = np.float32(0.0)
        return

    box = frame.get("box")
    if not _is_periodic(box):
        box = None
    frame[key] = np.array(
        [
            compute_min_pair_margin_single(
                coord,
                box,
                atype,
                requirement_half_thresholds(float(requirement.default), config.ntypes),
                screened=True,
            )
        ],
        dtype=requirement.resolved_dtype,
    )
    frame[f"find_{key}"] = np.float32(1.0)


def _normalize_box(box: np.ndarray, config: LmdbDecodeConfig) -> np.ndarray:
    """Return a flat cell in the requested precision."""
    return box.reshape(9).astype(_resolve_frame_dtype(config, "box"), copy=False)


def decode_lmdb_frame(
    raw: bytes,
    original_key: int,
    config: LmdbDecodeConfig,
    *,
    copy_arrays: bool,
    derive: bool = True,
    draw: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Decode and normalize one LMDB record.

    Parameters
    ----------
    raw
        Msgpack-encoded frame payload.
    original_key
        Integer LMDB frame key.
    config
        Decoder state independent of the LMDB environment.
    copy_arrays
        Whether encoded arrays are copied while unpacking. Batch decoding sets
        this to ``False`` because every value is copied exactly once into its
        preallocated batch destination.
    derive
        Set to ``False`` to compute derived fields on the assembled batch.
        Atom counts are still available to frame transforms.
    draw
        Sampler seed, rank, epoch, batch and row of this occurrence.
        Statistical and direct reads have no draw.

    Returns
    -------
    dict[str, Any]
        One normalized frame in DeePMD data-system convention.
    """
    requirements = config.data_requirements
    transform = config.frame_transform
    # A transform may use undeclared inputs, including the Hessian used to
    # construct probes. Otherwise discard unrelated arrays before conversion.
    select = config.select_fields and bool(requirements) and transform is None
    frame = {}
    for source, value in msgpack.unpackb(raw, raw=False).items():
        if source in _RECORD_METADATA:
            continue
        key = config.source_names.get(source) or canonical_data_key(source)
        if select and key.removeprefix("find_") not in config.batch_fields:
            continue
        frame[key] = _decode_value(value, copy_arrays=copy_arrays)

    if "box" in frame and isinstance(frame["box"], np.ndarray):
        frame["box"] = _normalize_box(frame["box"], config)
    if "atype" in frame and isinstance(frame["atype"], np.ndarray):
        source_types = config.lmdb_type_map
        validate_atom_types(
            frame["atype"],
            f"Atom types in LMDB frame {original_key} of {config.dataset}",
            len(source_types) if source_types is not None else None,
            dtype=np.int64,
        )
        frame["atype"] = frame["atype"].reshape(-1).astype(np.int64, copy=False)
        if config.type_remap is not None:
            atype = frame["atype"]
            real_atom_mask = atype >= 0
            real_types = atype[real_atom_mask]
            mapped = config.type_remap[real_types]
            unsupported = mapped < 0
            if np.any(unsupported):
                indices = np.unique(real_types[unsupported])
                missing = (
                    [config.lmdb_type_map[index] for index in indices]
                    if config.lmdb_type_map is not None
                    else indices.tolist()
                )
                raise ValueError(
                    f"LMDB frame {original_key} in '{config.dataset}' uses atom "
                    f"types {missing} not found in model type_map {config.type_map}"
                )
            frame["atype"] = atype.copy()
            frame["atype"][real_atom_mask] = mapped

    atype = frame.get("atype")
    frame_natoms = len(atype) if atype is not None else config.natoms

    # A registered field takes its axes from the task. Only stored values
    # are reshaped here. A transform can supply structured targets such as
    # integer tokens or Cartesian probes with their own component axes.
    for key, value in frame.items():
        layout = config.source_layouts.get(key)
        if layout is None or value is None:
            continue
        shape, dtype = layout
        if len(shape) == 2 and atype is not None:
            shape = (frame_natoms, shape[1])
        if f"find_{key}" in frame and not _frame_source_available(frame, key):
            if key in requirements or key in _STRUCTURAL_KEYS:
                continue
            # Statistics retain unregistered labels with per-frame masks.
            # Only an unspecified axis needs the stored component count.
            array = np.zeros(np.size(value) if -1 in shape else shape, dtype=dtype)
        else:
            array = np.asarray(value, dtype=dtype)
        if array.shape != shape:
            if key in config.expanded_types and array.size != math.prod(shape):
                # The decoded types are already in model order. A compact
                # tensor follows the selected sites of this particular frame.
                mask = np.isin(atype, config.expanded_types[key])
                if array.size == mask.sum() * shape[-1]:
                    array = expand_atomic_labels(array.reshape(-1, shape[-1]), mask)
            if -1 not in shape and array.size != math.prod(shape):
                raise ValueError(
                    f"LMDB field {key!r} in frame {original_key} of "
                    f"{config.dataset} expects shape {shape}, got {array.shape}"
                )
            array = array.reshape(shape)
        frame[key] = array

    if derive or transform is not None:
        sizes = np.array([frame_natoms], dtype=np.int64)
        types = atype if atype is not None else np.empty(0, dtype=np.int64)
        natoms = frame_type_counts(types[None, :], config.ntypes, sizes, np.int64)[0]
        frame["natoms"] = natoms
        frame["real_natoms_vec"] = natoms
    if derive and config.pair_margin is not None:
        _assign_frame_margin(frame, config.pair_margin, config)

    select_fields = config.select_fields and transform is not None
    if isinstance(transform, SampledFrameTransform):
        frame = transform(frame, original_key, dataset=config.dataset, draw=draw)
        select_fields = True
    elif transform is not None:
        frame = transform(frame, original_key)

    for key in list(frame):
        if key in _STRUCTURAL_KEYS or key in requirements:
            continue
        # A null payload cannot establish a column's dtype or shape.
        if frame[key] is None or (
            select_fields
            and requirements
            and key.removeprefix("find_") not in config.batch_fields
        ):
            del frame[key]
        elif not key.startswith("find_"):
            frame.setdefault(f"find_{key}", np.float32(1.0))

    for key, requirement in requirements.items():
        policy = requirement.source_policy
        # Derived fields are filled directly into the assembled batch.
        if not derive and policy == "derived":
            frame.pop(key, None)
            frame.pop(f"find_{key}", None)
            continue
        find_key = f"find_{key}"
        if _frame_source_available(frame, key):
            frame[find_key] = np.float32(1.0)
        else:
            _raise_if_mandatory_unavailable(
                frame,
                key,
                requirement,
                dataset=config.dataset,
                frame_index=original_key,
            )
            # A missing grid field gets its extent from the available fields.
            # A batched Hessian needs the final matrix width, including padding.
            if requirement.special_shape == "frame_major":
                frame.pop(key, None)
                frame[find_key] = np.float32(0.0)
                continue
            frame[find_key] = np.float32(policy == "default")
            if requirement.special_shape == "hessian":
                frame.pop(key, None)
                continue
            frame[key] = np.full(
                _field_shape(requirement, frame_natoms),
                requirement.default,
                dtype=requirement.resolved_dtype,
            )
        repeat = requirement.repeat
        if repeat != 1:
            # Repeated fields have one flattened component axis per frame.
            frame[key] = np.repeat(frame[key], repeat).astype(
                requirement.resolved_dtype, copy=False
            )

    if config.frame_major:
        # A query and its labels share one point axis. Normalize flat fields
        # before allocating the batch so equivalent source layouts can mix.
        extent = frame_major_extent(
            frame, config.frame_major, f"frame {original_key} of {config.dataset}"
        )
        for key, requirement in config.frame_major.items():
            shape = (extent, requirement.ndof)
            dtype = requirement.resolved_dtype
            if frame[f"find_{key}"]:
                frame[key] = np.asarray(frame[key], dtype=dtype).reshape(shape)
            else:
                frame[key] = np.full(shape, requirement.default, dtype=dtype)
                frame[f"find_{key}"] = np.float32(
                    requirement.source_policy == "default"
                )

    for key in _MODEL_CONDITIONS:
        frame.setdefault(
            f"find_{key}",
            np.float32(1.0 if key in frame else 0.0),
        )

    frame["fid"] = original_key
    return frame


def _batch_hessian(
    frame: dict[str, Any], key: str, width: int, config: LmdbDecodeConfig
) -> np.ndarray:
    """Resolve a Cartesian matrix at the atom width shared by the batch."""
    if key not in frame:
        field = config.hessians[key]
        # The destination copies the broadcast view directly into its row.
        value = np.asarray(field.default, dtype=field.resolved_dtype)
        return np.broadcast_to(value, ((3 * width) ** 2,))
    matrix = padded_hessian(
        frame[key], frame["atype"] >= 0, width, frame["fid"], config.dataset
    )
    return matrix.reshape(-1).astype(_resolve_frame_dtype(config, key), copy=False)


def _periodic_cells(boxes: np.ndarray) -> np.ndarray:
    """Return one periodicity flag per flattened cell."""
    return ~np.all(np.abs(boxes.reshape(-1, 9)) <= 1e-8, axis=1)


def _is_periodic(box: np.ndarray | None) -> bool:
    return box is not None and bool(_periodic_cells(box)[0])
