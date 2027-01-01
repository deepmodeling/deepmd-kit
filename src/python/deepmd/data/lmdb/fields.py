# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame decoding, type remapping and field requirements."""

import math
from collections.abc import (
    Callable,
    Collection,
    ItemsView,
    Mapping,
    Sequence,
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

import numpy as np

from deepmd.atomistic.charge_state import (
    CHARGE_STATE_WIDTH,
    charge_state_values,
    check_charge_state_cast,
)
from deepmd.atomistic.pair_distance import (
    compute_min_pair_margin_single,
)
from deepmd.atomistic.quantities import (
    component_size,
)
from deepmd.data.reading.columns import (
    canonical_data_key,
    expand_atomic_labels,
    matches_shape,
    padded_hessian,
    source_columns,
    source_shapes,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
    SampledFrameTransform,
    frame_major_extent,
    frame_type_counts,
    validate_atom_types,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.tensors.dtypes import (
    is_real_dtype,
)

from .codec import (
    decode_value,
    is_array,
    unpack_record,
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
_KEY_REMAP.update({f"find_{name}": f"find_{key}" for name, key in _KEY_REMAP.items()})

# Fields whose leading axis is the atom axis, and which a mixed-nloc batch must
# therefore pad to the batch-wide atom count. Membership cannot be inferred
# from array shapes: a frame with ``nloc == 9`` makes ``virial`` (shape ``(9,)``)
# indistinguishable from a per-atom field, and ``nloc == 2`` does the same for
# a two-component ``fparam``. The registered data requirements carry the
# authoritative ``atomic`` flag. These fields have one row per atom even
# when no requirement names them.
_PER_ATOM_KEYS = frozenset(
    {
        "coord",
        "atype",
        "aparam",
        "force",
        "spin",
        "atom_ener",
        "atom_energy",
        "atom_force",
        "atom_virial",
    }
)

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

_GEOMETRY = frozenset({"coord", "atype", "box"})
_STRUCTURAL_KEYS = _GEOMETRY | {"natoms", "real_natoms_vec", "fid", "frame_mask"}

_RECORD_METADATA = frozenset({"atom_numbs", "atom_names", "orig", "default_mesh"})

_MODEL_CONDITIONS = ("fparam", "aparam", "spin", "charge_spin")
_STANDARD_LABELS = frozenset({"energy", "force", "virial"})

# Standard source fields retain their axes even for a reader without a task.
# A stored frame can include a singleton frame axis or omit a scalar axis.
_SOURCE_SHAPES = {
    "energy": (1,),
    "force": (-1, 3),
    "virial": (9,),
    "atom_ener": (-1, 1),
    "fparam": (-1,),
    "charge_spin": (CHARGE_STATE_WIDTH,),
}


def column_aliases(columns: Mapping[str, tuple[str, ...]]) -> dict[str, str]:
    """Bind fixed and task-specific storage names together with their flags."""
    aliases = _KEY_REMAP.copy()
    for key, sources in columns.items():
        for source in sources:
            if source in aliases and aliases[source] != key:
                raise ValueError(
                    f"LMDB column {source!r} cannot supply both {aliases[source]!r} and {key!r}"
                )
            aliases[source] = key
            aliases[f"find_{source}"] = f"find_{key}"
    return aliases


def _frame_columns(record: dict[str, Any]) -> ItemsView[str, Any]:
    """Separate a freshly unpacked frame's metadata from its numeric columns."""
    metadata = record.get("__metadata__")
    if isinstance(metadata, dict) and not is_array(metadata):
        del record["__metadata__"]
    return record.items()


def _remap_keys(frame: dict[str, Any]) -> dict[str, Any]:
    """Remap LMDB key names to the canonical in-memory DeePMD convention."""
    return {
        _KEY_REMAP.get(key) or canonical_data_key(key): value
        for key, value in _frame_columns(frame)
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
        Limit decoding to the selected task's inputs and labels.
    source_index
        File occurrence in the caller's expanded source list.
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
    source_index: int = 0

    def __post_init__(self) -> None:
        # A vacant site's index (-1) selects the last row and stays vacant.
        self.type_rows = None
        self.has_unknown = False
        if self.type_remap is not None:
            self.type_rows = np.append(self.type_remap, np.int64(-1))
            self.has_unknown = bool((self.type_remap < 0).any())
        items = list(self.data_requirements.values())
        self.data_requirements = {}
        self.add_data_requirements(items)

    def add_data_requirements(self, items: list[DataRequirementItem]) -> None:
        """Bind training and validation to the same in-memory column names."""
        for item in items:
            key = canonical_data_key(item.key, atomic=item.atomic)
            if key in _RECORD_METADATA or _KEY_REMAP.get(key) in _STRUCTURAL_KEYS:
                raise ValueError(f"LMDB field {key!r} is reserved for structure data.")
            self.data_requirements[key] = item
        self._resolve_source_layouts()

    def for_validation(
        self, requirements: list[DataRequirementItem] | None = None
    ) -> "LmdbDecodeConfig":
        """Replay sampled supervision only when retaining the sampled fields."""
        if requirements is not None:
            return replace(
                self,
                data_requirements={item.key: item for item in requirements},
                select_fields=True,
                frame_transform=None,
            )
        transform = self.frame_transform
        return replace(
            self,
            frame_transform=copy(transform)
            if isinstance(transform, SampledFrameTransform)
            else None,
        )

    def _resolve_source_layouts(self) -> None:
        """Resolve fixed-width columns once, leaving the frame's atom count open."""
        self.source_names = column_aliases(source_columns(self.data_requirements))
        self.batch_fields = _STRUCTURAL_KEYS.union(self.data_requirements)
        self.atom_strides = dict.fromkeys(_PER_ATOM_KEYS, 1)
        shapes = _SOURCE_SHAPES.copy()
        self.expanded_types = {}
        self.components = {}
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
            if key in _GEOMETRY or special_shape or policy == "derived":
                shapes.pop(key, None)
            else:
                shapes[key] = _field_shape(requirement, -1)
                self.components[key] = tuple(
                    component_size(axis)
                    for axis in requirement.source_quantity.axes
                    if axis != "atom"
                )
        self.coord_dtype = _resolve_frame_dtype(self, "coord")
        self.box_dtype = _resolve_frame_dtype(self, "box")
        self.source_layouts = {
            key: (shape, _resolve_frame_dtype(self, key))
            for key, shape in shapes.items()
        }

    def project_geometry(self, data: dict[str, Any]) -> None:
        """Apply the requested output precision after distance screening."""
        if data.get("coord") is not None:
            data["coord"] = data["coord"].astype(self.coord_dtype, copy=False)
        if data.get("box") is not None:
            data["box"] = data["box"].astype(self.box_dtype, copy=False)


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
    source_present = is_array(value) or isinstance(
        value, (np.generic, int, float, bool)
    )
    find_key = f"find_{key}"
    return source_present and bool(frame.get(find_key, True))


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
        find_value = float(np.asarray(frame[find_key]).item())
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


def assign_frame_margin(
    frame: dict[str, Any],
    requirement: DataRequirementItem,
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
                float(requirement.default),
                screened=True,
            )
        ],
        dtype=requirement.resolved_dtype,
    )
    frame[f"find_{key}"] = np.float32(1.0)


def _normalize_types(
    values: np.ndarray, index: int, config: LmdbDecodeConfig
) -> np.ndarray:
    """Validate stored indices, then remap occupied sites to the model order."""
    context = f"Atom types in LMDB frame {index} of {config.dataset}"
    if not isinstance(values, np.ndarray) or (
        values.ndim > 1 and values.squeeze().ndim > 1
    ):
        raise ValueError(f"{context} must form a single vector")
    names = config.lmdb_type_map
    if names is None:
        names = config.type_map or None
    limit = len(names) if names is not None else config.ntypes or None
    validate_atom_types(values, context, limit, dtype=np.int64)
    types = values.reshape(-1).astype(np.int64, copy=False)
    if config.type_rows is None:
        return types
    mapped = config.type_rows[types]
    if config.has_unknown and (unsupported := (mapped < 0) & (types >= 0)).any():
        indices = np.unique(types[unsupported])
        missing = (
            [config.lmdb_type_map[i] for i in indices]
            if config.lmdb_type_map is not None
            else indices.tolist()
        )
        raise ValueError(
            f"LMDB frame {index} in '{config.dataset}' uses atom "
            f"types {missing} not found in model type_map {config.type_map}"
        )
    return mapped


def _normalize_coord(
    values: np.ndarray, index: int, config: LmdbDecodeConfig
) -> np.ndarray:
    """Accept Cartesian triples or a flat vector with an optional frame axis."""
    coord = np.asarray(values)
    dtype = np.float64 if config.pair_margin is not None else config.coord_dtype
    if coord.ndim == 2 and coord.shape[1] == 3 and coord.dtype == dtype:
        return coord
    shape = coord.shape
    if coord.ndim > 1 and shape[0] == 1:
        shape = shape[1:]
    flat = len(shape) == 1 and shape[0] % 3 == 0
    triples = len(shape) == 2 and shape[1] == 3
    if coord.dtype.kind not in "iuf" or not (flat or triples):
        raise ValueError(
            f"Expected Cartesian triples in LMDB frame {index} of {config.dataset}, "
            f"got coordinates of shape {coord.shape}"
        )
    return coord.reshape(-1, 3).astype(dtype, copy=False)


def normalize_box(box: np.ndarray, dataset: str) -> np.ndarray:
    """Canonicalize absent cells before any model precision conversion."""
    if not isinstance(box, np.ndarray) or box.dtype.kind not in "iuf" or box.size != 9:
        raise ValueError(f"Expected nine numeric cell components in {dataset}")
    cell = box.reshape(9).astype(np.float64, copy=False)
    if not np.isfinite(cell).all():
        raise ValueError(f"Non-finite LMDB cell in {dataset}")
    if np.all(np.abs(cell) <= 1e-8):
        return np.zeros(9, dtype=np.float64)
    return cell


def validate_cells(
    boxes: np.ndarray, keys: Sequence[int], config: LmdbDecodeConfig
) -> None:
    """Require invertible periodic cells, retaining the zero-cell convention."""
    singular = np.linalg.slogdet(boxes.reshape(-1, 3, 3))[0] == 0
    if singular.any():
        invalid = np.flatnonzero(singular & _periodic_cells(boxes))
        if invalid.size:
            raise ValueError(
                f"Singular LMDB cell in frame {keys[invalid[0]]} of {config.dataset}"
            )


def _decode_flag(key: str, value: Any, index: int, dataset: str) -> bool | float:
    """Decode one explicit availability flag or frame mask."""
    try:
        flag = np.asarray(decode_value(value, copy_arrays=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid LMDB {key} in frame {index} of {dataset}: {exc}"
        ) from exc
    if (
        flag.size != 1
        or flag.dtype.kind not in "biuf"
        or not math.isfinite(flag.item())
    ):
        raise ValueError(
            f"LMDB {key} in frame {index} of {dataset} must contain one finite value"
        )
    scalar = flag.item()
    if key == "frame_mask":
        if scalar not in (0, 1):
            raise ValueError(
                f"LMDB frame_mask in frame {index} of {dataset} "
                f"must contain one boolean value, got {scalar!r}"
            )
        return bool(scalar)
    if not scalar and key in {"find_coord", "find_atype"}:
        raise ValueError(
            f"Required geometry marked absent by {key} in LMDB frame {index} of {dataset}"
        )
    return scalar


def decode_columns(
    raw: bytes,
    original_key: int,
    dataset: str,
    aliases: Mapping[str, str],
    selected: Collection[str] | None,
    *,
    bound: Collection[str] | None = None,
    copy_arrays: bool = False,
    for_publication: bool = False,
) -> dict[str, Any]:
    """Decode selected storage fields without manufacturing absent values."""
    if bound is None:
        bound = selected or ()
    try:
        record = unpack_record(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid LMDB record in frame {original_key} of {dataset}: {exc}"
        ) from exc
    frame = {}
    for source, value in _frame_columns(record):
        if not isinstance(source, str):
            raise ValueError(
                f"Invalid field name {source!r} in LMDB frame {original_key} of {dataset}"
            )
        if source in _RECORD_METADATA:
            if not for_publication:
                continue
            if source == "atom_names":
                frame[source] = value
                continue
        key = aliases.get(source)
        if key is None:
            key = canonical_data_key(source)
            # An unrelated column can share an internal key or atomic alias.
            # Only declared source names may supply a bound field.
            if key.removeprefix("find_") in bound:
                continue
        # Publication checks fixed aliases independently of task-specific
        # bindings such as the literal atomic_* frame properties.
        if key in frame or (for_publication and source in _KEY_REMAP and key in record):
            raise ValueError(
                f"Duplicate {key!r} in LMDB frame {original_key} of {dataset}"
            )
        if key == "frame_mask" or key.startswith("find_"):
            keep = selected is None or key.removeprefix("find_") in selected
            if not keep and not for_publication:
                continue
            flag = _decode_flag(key, value, original_key, dataset)
            if keep:
                frame[key] = flag
        elif for_publication or selected is None or key in selected:
            try:
                decoded = decode_value(value, copy_arrays=copy_arrays)
                if (
                    for_publication
                    and key in _STANDARD_LABELS
                    and decoded is not None
                    and np.asarray(decoded).dtype.kind not in "iuf"
                ):
                    raise ValueError("Expected a numeric array.")
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"Invalid LMDB array {source!r} in frame {original_key} "
                    f"of {dataset}: {exc}"
                ) from exc
            if selected is None or key in selected:
                frame[key] = decoded

    # A masked cell is an absent optional input in both geometry and publication.
    if not frame.get("find_box", True):
        frame.pop("box", None)
    return frame


def _decode_fields(
    raw: bytes,
    original_key: int,
    config: LmdbDecodeConfig,
    copy_arrays: bool,
    selected: frozenset[str] | None,
    *,
    for_publication: bool = False,
) -> dict[str, Any]:
    """Unpack selected columns and map real atom indices into the model domain."""
    frame = decode_columns(
        raw,
        original_key,
        config.dataset,
        config.source_names,
        selected,
        bound=config.data_requirements,
        copy_arrays=copy_arrays,
        for_publication=for_publication,
    )
    if frame.get("coord") is not None:
        frame["coord"] = _normalize_coord(frame["coord"], original_key, config)
    if frame.get("box") is not None:
        frame["box"] = normalize_box(frame["box"], config.dataset)
    if frame.get("atype") is not None:
        frame["atype"] = _normalize_types(frame["atype"], original_key, config)
        coord = frame.get("coord")
        if coord is not None and not np.isfinite(coord).all():
            types = frame["atype"]
            if len(types) != len(coord) or not np.isfinite(coord[types >= 0]).all():
                raise ValueError(
                    f"Non-finite coordinates in LMDB frame {original_key} of {config.dataset}"
                )
    return frame


def require_geometry(
    frame: dict[str, Any], original_key: int, config: LmdbDecodeConfig
) -> None:
    """Require a position and an element index for every site consumed together."""
    for key in ("coord", "atype"):
        if not isinstance(frame.get(key), np.ndarray):
            raise ValueError(
                f"Missing {key!r} in LMDB frame {original_key} of {config.dataset}"
            )
    if frame["coord"].size != 3 * len(frame["atype"]) or not frame["atype"].size:
        raise ValueError(
            f"Inconsistent coordinates and atom types in LMDB frame {original_key} "
            f"of {config.dataset}"
        )


def decode_lmdb_geometry(
    raw: bytes,
    original_key: int,
    config: LmdbDecodeConfig,
    *,
    for_publication: bool = False,
) -> dict[str, Any]:
    """Read geometry, checking every encoded column before raw record publication."""
    frame = _decode_fields(
        raw,
        original_key,
        config,
        False,
        _GEOMETRY,
        for_publication=for_publication,
    )
    require_geometry(frame, original_key, config)
    if frame.get("box") is not None:
        validate_cells(frame["box"], [original_key], config)
    return frame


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
        Whether encoded arrays are copied while unpacking. Batch decoding
        borrows encoded buffers until their values are written to the batch.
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
    selected = config.batch_fields if config.select_fields else None
    if selected is not None and transform is not None:
        extra = (
            transform.source_fields
            if isinstance(transform, SampledFrameTransform)
            else None
        )
        selected = None if extra is None else selected | extra
    frame = _decode_fields(raw, original_key, config, copy_arrays, selected)
    if derive and frame.get("box") is not None:
        validate_cells(frame["box"], [original_key], config)
    atype = frame.get("atype")
    frame_natoms = len(atype) if atype is not None else config.natoms

    # A registered field takes its axes from the task. Only stored values
    # are reshaped here. A transform can supply structured targets such as
    # integer tokens or Cartesian probes with their own component axes.
    for key, value in frame.items():
        if (
            value is not None
            and key != "charge_spin"
            and (key in requirements or key in _SOURCE_SHAPES)
            and frame.get(f"find_{key}", True)
            and not is_real_dtype(np.asarray(value).dtype)
        ):
            raise ValueError(
                f"LMDB field {key!r} in frame {original_key} of {config.dataset} "
                f"expects real values, got {np.asarray(value).dtype}"
            )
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
        elif key == "charge_spin" and key in requirements:
            array = charge_state_values(value)
            check_charge_state_cast(array, dtype)
            array = array.astype(dtype, copy=False)
        else:
            array = np.asarray(value, dtype=dtype)
        if array.shape != shape:
            components = config.components.get(key)
            if components is None:
                components = (3, 3) if key == "virial" else shape[-1:]
            row = 0 if len(shape) == 2 else None
            dimensions = (frame_natoms, *components) if row == 0 else components
            choices = source_shapes(array.shape, row, lmdb=True)
            if -1 not in shape and not matches_shape(dimensions, row, choices):
                if key in config.expanded_types:
                    mask = np.isin(atype, config.expanded_types[key]) & (atype >= 0)
                    compact = (int(mask.sum()), *components)
                    if matches_shape(compact, row, choices):
                        frame[key] = expand_atomic_labels(
                            array.reshape(-1, shape[-1]), mask
                        )
                        continue
                raise ValueError(
                    f"LMDB field {key!r} in frame {original_key} of "
                    f"{config.dataset} expects shape {dimensions}, got {array.shape}"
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
        if config.pair_margin is not None:
            assign_frame_margin(frame, config.pair_margin)
        config.project_geometry(frame)

    select_fields = config.select_fields and transform is not None
    if isinstance(transform, SampledFrameTransform):
        frame = transform(frame, original_key, dataset=config.dataset, draw=draw)
        select_fields = config.select_fields or bool(requirements)
    elif transform is not None:
        frame = transform(frame, original_key)

    if "frame_mask" in frame:
        mask = np.asarray(frame["frame_mask"])
        if mask.size != 1 or mask.dtype.kind not in "biuf" or mask.item() not in (0, 1):
            raise ValueError(
                f"LMDB frame_mask in frame {original_key} of {config.dataset} "
                f"must contain one boolean value, got {mask!r}"
            )
        frame["frame_mask"] = bool(mask.item())

    for key in list(frame):
        if key in _STRUCTURAL_KEYS or key in requirements:
            continue
        # A null payload cannot establish a column's dtype or shape.
        if frame[key] is None or (
            select_fields and key.removeprefix("find_") not in config.batch_fields
        ):
            del frame[key]
        elif key.startswith("find_"):
            # Registered fields resolve their own defaults below.
            field = key.removeprefix("find_")
            if field not in requirements:
                frame[key] = np.float32(_frame_source_available(frame, field))
        else:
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
    return boxes.reshape(-1, 9).any(axis=1)


def _is_periodic(box: np.ndarray | None) -> bool:
    return box is not None and bool(_periodic_cells(box)[0])
