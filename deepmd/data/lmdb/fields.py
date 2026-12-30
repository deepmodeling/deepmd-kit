# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame decoding, type remapping and field requirements."""

import logging
import math
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import msgpack
import numpy as np

from deepmd.data.distance import (
    compute_min_pair_margin_single,
    requirement_half_thresholds,
)
from deepmd.data.fields import (
    DataRequirementItem,
    atomic_source_names,
    canonical_data_key,
    frame_major_extent,
    frame_type_counts,
    requirement_source_policy,
    requirement_value,
)
from deepmd.env import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)

log = logging.getLogger(__name__)


# LMDB key → DeePMD convention
_KEY_REMAP = {
    "coords": "coord",
    "cells": "box",
    "energies": "energy",
    "forces": "force",
    "atom_types": "atype",
    "virials": "virial",
}

# Keys whose high_prec is always True in the standard pipeline
# (energy is set by Loss DataRequirementItem; reduce() also sets high_prec=True)
_HIGH_PREC_KEYS = frozenset({"energy"})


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
        "default_mesh",
        "natoms",
        "real_natoms_vec",
        "pair_margin",
    }
)

_STRUCTURAL_KEYS = frozenset(
    {"coord", "box", "atype", "natoms", "real_natoms_vec", "fid"}
)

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


def _decode_array(obj: dict, *, copy: bool = True) -> np.ndarray:
    """Reconstruct ndarray from msgpack-encoded dict with {type, shape, data}.

    Handles both string keys ("type", "data") and byte keys (b"type", b"data").
    """
    dtype_key = "type" if "type" in obj else b"type"
    data_key = "data" if "data" in obj else b"data"
    shape_key = "shape" if "shape" in obj else b"shape"
    dtype = np.dtype(obj[dtype_key])
    data = obj[data_key]
    if shape_key in obj:
        shape = tuple(obj[shape_key])
    else:
        shape = (len(data) // dtype.itemsize,)
    array = np.frombuffer(data, dtype=dtype).reshape(shape)
    return array.copy() if copy else array


def _is_encoded_array(val: Any) -> bool:
    """Check if a value is a msgpack-encoded ndarray dict."""
    if not isinstance(val, dict):
        return False
    return ("data" in val and "type" in val) or (b"data" in val and b"type" in val)


def _decode_value(val: Any, *, copy_arrays: bool = True) -> Any:
    """Decode a value: encoded array -> ndarray, list of encoded -> list of ndarray, else pass through."""
    if _is_encoded_array(val):
        return _decode_array(val, copy=copy_arrays)
    elif isinstance(val, list) and len(val) > 0 and _is_encoded_array(val[0]):
        return [_decode_array(item, copy=copy_arrays) for item in val]
    return val


def _remap_keys(frame: dict[str, Any]) -> dict[str, Any]:
    """Remap LMDB key names to the canonical in-memory DeePMD convention."""
    return {
        _KEY_REMAP.get(key) or canonical_data_key(key): value
        for key, value in frame.items()
    }


def _make_type_remap(
    lmdb_type_map: list[str] | None, type_map: list[str] | None
) -> np.ndarray | None:
    """Map declared source types to model indices, marking unsupported entries."""
    if (
        lmdb_type_map is None
        or type_map is None
        or list(lmdb_type_map) == list(type_map)
    ):
        return None
    remap = np.array(
        [type_map.index(name) if name in type_map else -1 for name in lmdb_type_map],
        dtype=np.int32,
    )
    log.info(
        "Type remapping: LMDB %s -> model %s, remap=%s",
        lmdb_type_map,
        type_map,
        remap,
    )
    return remap


class SampledFrameTransform(ABC):
    """A pure frame transform keyed by the logical draw, safe to prefetch."""

    @abstractmethod
    def __call__(
        self,
        frame: dict[str, Any],
        frame_index: int,
        *,
        dataset: str = "",
        draw: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """Return transformed fields independently of the decoder process."""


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
        ``None``, the default, leaves decoding unchanged.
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
    data_requirements: dict[str, Any]
    dataset: str = "<unknown LMDB>"
    type_map: list[str] | None = None
    frame_transform: Callable[[dict[str, Any], int], dict[str, Any]] | None = None
    lmdb_type_map: list[str] | None = None
    select_fields: bool = False

    def __post_init__(self) -> None:
        if self.data_requirements:
            self.data_requirements = {
                canonical_data_key(key, atomic=item["atomic"]): item
                for key, item in self.data_requirements.items()
            }
        self._resolve_source_layouts()

    def add_data_requirement(self, items: list[DataRequirementItem]) -> None:
        """Bind training and validation to the same in-memory column names."""
        for item in items:
            key = canonical_data_key(item.key, atomic=item.atomic)
            self.data_requirements[key] = item
        self._resolve_source_layouts()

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
            | {"default_mesh", "frame_mask"}
            | self.optional_labels
            | self.data_requirements.keys()
        )
        self.atom_strides = dict.fromkeys(_PER_ATOM_KEYS | atomic_labels, 1)
        shapes = _SOURCE_SHAPES.copy()
        self.frame_fields = []
        self.frame_major = {}
        self.derived = {}
        for key, requirement in self.data_requirements.items():
            policy = requirement_source_policy(requirement)
            repeat = requirement_value(requirement, "repeat", 1)
            self.frame_fields.append((key, requirement, policy, repeat))
            if policy == "derived":
                self.derived[key] = requirement
            if requirement["atomic"]:
                # Repeated components occupy one flattened atom-major axis.
                self.atom_strides[key] = (
                    1 if repeat == 1 else repeat * requirement["ndof"]
                )
            else:
                self.atom_strides.pop(key, None)
            special_shape = requirement_value(requirement, "special_shape", None)
            if special_shape == "frame_major":
                self.frame_major[key] = requirement
            if (
                key in {"atype", "box", "hessian"}
                or special_shape
                or policy == "derived"
            ):
                shapes.pop(key, None)
            else:
                shapes[key] = _field_shape(requirement, -1)
        self.source_layouts = {
            key: (shape, _resolve_frame_dtype(self, key))
            for key, shape in shapes.items()
        }


def _requirement_dtype(requirement: Any) -> np.dtype:
    """Resolve a field's explicit dtype or precision policy."""
    dtype = requirement_value(requirement, "dtype", None)
    if dtype is not None:
        return np.dtype(dtype)
    return np.dtype(
        GLOBAL_ENER_FLOAT_PRECISION
        if requirement_value(requirement, "high_prec", False)
        else GLOBAL_NP_FLOAT_PRECISION
    )


def _field_shape(requirement: Any, natoms: int) -> tuple[int, ...]:
    """Use the same component axes for stored and defaulted fields."""
    ndof = requirement["ndof"]
    return (natoms, ndof) if requirement["atomic"] else (ndof,)


def _resolve_frame_dtype(config: LmdbDecodeConfig, key: str) -> np.dtype:
    """Resolve one decoded field's output dtype."""
    requirement = config.data_requirements.get(key)
    if requirement is not None:
        return _requirement_dtype(requirement)
    if key in _HIGH_PREC_KEYS:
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
    requirement: Any,
    *,
    dataset: str,
    frame_index: int,
) -> None:
    """Reject unavailable mandatory data at the shared frame boundary."""
    if not requirement_value(requirement, "must", False):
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


def _derived_half_thresholds(
    requirement: Any,
    config: LmdbDecodeConfig,
) -> np.ndarray:
    """Resolve the per-type half-thresholds a derived margin measures against.

    Parameters
    ----------
    requirement : Any
        The data requirement, whose default carries the filter distance in Å.
    config : LmdbDecodeConfig
        Decoder state, which carries the number of model types.

    Returns
    -------
    np.ndarray
        Half-thresholds in Å with shape ``(ntypes,)``, read-only because every
        frame of a decoder shares one table.
    """
    return requirement_half_thresholds(
        float(requirement_value(requirement, "default", 0.0)),
        config.ntypes,
    )


def _resolve_derived_requirement(
    frame: dict[str, Any],
    key: str,
    requirement: Any,
    config: LmdbDecodeConfig,
) -> None:
    """Resolve one derived field from normalized structural frame data."""
    if key != "pair_margin":
        raise ValueError(f"Unsupported derived LMDB field {key!r}")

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
                _derived_half_thresholds(requirement, config),
                screened=True,
            )
        ],
        dtype=_resolve_frame_dtype(config, key),
    )
    frame[f"find_{key}"] = np.float32(1.0)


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
        Whether the derived data requirements are resolved on this frame.
        Batch decoding defers type counts when no frame transform needs them.
        It sets this to ``False`` and resolves them once on the
        assembled batch, where the geometric scan they need runs over all
        frames at once.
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
        if source in ("atom_numbs", "atom_names", "orig"):
            continue
        key = config.source_names.get(source) or canonical_data_key(source)
        if select and key.removeprefix("find_") not in config.batch_fields:
            continue
        frame[key] = _decode_value(value, copy_arrays=copy_arrays)

    if "box" in frame and isinstance(frame["box"], np.ndarray):
        frame["box"] = _normalize_box(frame["box"], config)
    if "atype" in frame and isinstance(frame["atype"], np.ndarray):
        frame["atype"] = frame["atype"].reshape(-1).astype(np.int64, copy=False)
        if config.type_remap is not None:
            atype = frame["atype"]
            real_atom_mask = atype >= 0
            real_types = atype[real_atom_mask]
            # Negative input sentinels are not lookup indices. Positive indices
            # retain NumPy's bounds checks for malformed source type indices.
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
    if derive:
        for key, requirement in config.derived.items():
            _resolve_derived_requirement(frame, key, requirement, config)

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

    for key, requirement, policy, repeat in config.frame_fields:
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
            frame[find_key] = np.float32(policy == "default")
            frame[key] = np.full(
                _field_shape(requirement, frame_natoms),
                requirement["default"],
                dtype=_requirement_dtype(requirement),
            )
        if repeat != 1:
            # Repeated fields have one flattened component axis per frame.
            frame[key] = np.repeat(frame[key], repeat).astype(
                _requirement_dtype(requirement), copy=False
            )

    if config.frame_major:
        # A query and its labels share one point axis. Normalize flat fields
        # before allocating the batch so equivalent source layouts can mix.
        extent = frame_major_extent(
            frame, config.frame_major, f"frame {original_key} of {config.dataset}"
        )
        for key, requirement in config.frame_major.items():
            shape = (extent, requirement["ndof"])
            dtype = _requirement_dtype(requirement)
            if frame[f"find_{key}"]:
                frame[key] = np.asarray(frame[key], dtype=dtype).reshape(shape)
            else:
                frame[key] = np.full(shape, requirement["default"], dtype=dtype)

    for key in _MODEL_CONDITIONS:
        frame.setdefault(
            f"find_{key}",
            np.float32(1.0 if key in frame else 0.0),
        )

    frame["fid"] = original_key
    return frame


def _periodic_cells(boxes: np.ndarray) -> np.ndarray:
    """Return one periodicity flag per flattened cell."""
    return ~np.all(np.abs(boxes.reshape(-1, 9)) <= 1e-8, axis=1)


def _is_periodic(box: np.ndarray | None) -> bool:
    return box is not None and bool(_periodic_cells(box)[0])
