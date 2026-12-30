# SPDX-License-Identifier: LGPL-3.0-or-later
"""Field requirements and source availability shared by data readers."""

import math
from collections.abc import (
    Iterable,
    Mapping,
    Sequence,
)
from typing import (
    Any,
    Literal,
    cast,
)

import numpy as np

from deepmd.utils.path import (
    DPPath,
)

DataRequirementSourcePolicy = Literal["tracked", "default", "derived"]


def canonical_data_key(key: str, *, atomic: bool = True) -> str:
    """Resolve atomic label aliases while preserving literal frame field names."""
    if not atomic:
        return key
    if key.startswith("atomic_"):
        return "atom_" + key.removeprefix("atomic_")
    if key.startswith("find_atomic_"):
        return "find_atom_" + key.removeprefix("find_atomic_")
    return key


def atomic_source_names(requirements: Mapping[str, Any]) -> dict[str, str]:
    """Bind atomic_ source names, giving declared frame properties priority."""
    names = {}
    for key, field in requirements.items():
        if key.startswith("atom_"):
            source = f"atomic_{key[5:]}"
        elif key.startswith("atomic_"):
            source = key
        else:
            continue
        names[source] = (
            key if field["atomic"] and source not in requirements else source
        )
    return names


def frame_major_extent(
    data: dict[str, Any],
    requirements: dict[str, dict[str, Any]],
    source: DPPath | str,
    *,
    batched: bool = False,
) -> int:
    """Check the shared point count of available grid and density fields.

    Each frame stores either a flat array or a point axis followed by its
    components. Missing fields have no extent and impose no shape constraint.
    """
    extents = {}
    for key, requirement in requirements.items():
        if requirement.get("special_shape") != "frame_major" or not np.any(
            data.get(f"find_{key}", False)
        ):
            continue
        shape = np.shape(data[key])
        width = math.prod(shape[1:] if batched else shape)
        points, remainder = divmod(width, requirement["ndof"])
        if remainder or not points:
            raise ValueError(
                f"Invalid shape {shape} for {key} in {source}: expected a positive "
                f"multiple of ndof {requirement['ndof']} per frame"
            )
        extents[key] = points
    if len(set(extents.values())) > 1:
        raise ValueError(
            f"The frame-major data in {source} have inconsistent extents {extents}. "
            "Grid and density labels must share the same number of points."
        )
    return next(iter(extents.values()), 0)


def batch_find_flag(values: Sequence[float] | np.ndarray) -> np.float32 | np.ndarray:
    """Preserve frame order for mixed availability and scalar flags otherwise."""
    flags = np.asarray(values, dtype=np.float32).reshape(-1)
    if not flags.size:
        return np.float32(0.0)
    if np.all(flags == flags[0]):
        return flags[0]
    return flags


def require_scalar_find_flag(key: str, value: np.float32 | np.ndarray) -> np.float32:
    """Validate batch-wide availability for consumers with scalar loss weights."""
    if np.ndim(value):
        raise ValueError(
            f"This backend requires uniform {key} within each batch. "
            "Separate systems by label availability or use a batch size of one."
        )
    return np.float32(value)


def requirement_value(requirement: Any, key: str, default: Any) -> Any:
    """Read a field option from a requirement object or a dictionary."""
    if isinstance(requirement, Mapping):
        return requirement.get(key, default)
    return getattr(requirement, key, default)


def requirement_source_policy(requirement: Any) -> DataRequirementSourcePolicy:
    """Resolve how a reader treats an absent source field."""
    policy = requirement_value(requirement, "source_policy", "tracked")
    if policy == "tracked":
        return "tracked"
    return _check_source_policy(
        policy,
        requirement_value(requirement, "must", False),
        requirement_value(requirement, "key", None),
    )


def _check_source_policy(
    policy: str, must: bool, key: str | None
) -> DataRequirementSourcePolicy:
    if policy not in {"tracked", "default", "derived"}:
        raise ValueError(
            f"source_policy must be 'tracked', 'default', or 'derived', got {policy!r}"
        )
    if policy != "tracked" and must:
        raise ValueError(
            f"mandatory data requirement {key!r} cannot use source_policy={policy!r}"
        )
    return cast("DataRequirementSourcePolicy", policy)


def availability_requirement_keys(requirements: Mapping[str, Any]) -> tuple[str, ...]:
    """Only optional tracked fields need source-specific availability flags."""
    return tuple(
        sorted(
            key
            for key, requirement in requirements.items()
            if requirement_source_policy(requirement) == "tracked"
            and not requirement_value(requirement, "must", False)
        )
    )


def frame_type_counts(
    types: np.ndarray,
    ntypes: int,
    sizes: np.ndarray,
    dtype: Any,
) -> np.ndarray:
    """Count types over rectangular frames or a concatenated atom axis.

    The type array has shape (F, N) or (sum(sizes),). The first two columns
    count atom slots. The final bin of each frame
    collects virtual and out-of-domain types and is omitted from the result.
    """
    frames = len(sizes)
    offsets = np.arange(frames, dtype=np.int64) * (ntypes + 1)
    bins = np.where((types >= 0) & (types < ntypes), types, ntypes)
    bins = bins + (np.repeat(offsets, sizes) if types.ndim == 1 else offsets[:, None])
    counts = np.bincount(bins.ravel(), minlength=frames * (ntypes + 1))
    result = np.empty((frames, ntypes + 2), dtype=dtype)
    result[:, :2] = sizes[:, None]
    result[:, 2:] = counts.reshape(frames, ntypes + 1)[:, :ntypes]
    return result


class DataBatch(dict[str, Any]):
    """Carry source-specific execution context without adding model input fields."""

    def __init__(
        self,
        values: Mapping[str, Any],
        pair_filter_enabled: bool | None = None,
        *,
        per_atom_strides: Mapping[str, int] | None = None,
        optional_labels: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(values)
        self.pair_filter_enabled = pair_filter_enabled
        if isinstance(values, DataBatch):
            per_atom_strides = values.per_atom_strides
            optional_labels = values.optional_labels
        self.per_atom_strides = per_atom_strides
        self.optional_labels = optional_labels


class DataRequirementItem:
    """A class to store the data requirement for data systems.

    Parameters
    ----------
    key
        The key of the item. The corresponding data is stored in `sys_path/set.*/key.npy`
    ndof
        The number of dof
    atomic
        The item is an atomic property.
        If False, the size of the data should be nframes x ndof
        If True, the size of data should be nframes x natoms x ndof
    must
        The data file `sys_path/set.*/key.npy` must exist.
        Optional tracked fields report missing data through ``find_<key>``.
    high_prec
        Load the data and store in float64, otherwise in float32
    type_sel
        Select certain type of atoms
    repeat
        Each component is repeated consecutively along the last axis.
    default : float, default=0.
        default value of data
    dtype : np.dtype, optional
        the dtype of data, overwrites `high_prec` if provided
    output_natoms_for_type_sel : bool, optional
        if True and type_sel is True, the atomic dimension will be natoms instead of nsel
    special_shape : str, optional
        Name of a loader-defined non-standard shape contract. ``"hessian"``
        stores one full-frame ``(3 * natoms) x (3 * natoms)`` matrix per frame.
        ``"frame_major"`` stores one variable-length ``(npoints, ndof)`` array
        per frame (e.g. grid/density), kept frame-major without natoms
        reshaping.
    source_policy : {"tracked", "default", "derived"}, optional
        How source availability affects the consumer. ``"tracked"`` keeps
        source presence in the ``find_*`` contract. ``"default"`` treats the
        configured default as valid input and reports the resolved field
        available. ``"derived"`` computes the value from structural frame
        data. Only optional tracked fields can have mixed availability
        within one batch.
    """

    def __init__(
        self,
        key: str,
        ndof: int,
        atomic: bool = False,
        must: bool = False,
        high_prec: bool = False,
        type_sel: list[int] | None = None,
        repeat: int = 1,
        default: float = 0.0,
        dtype: np.dtype | None = None,
        output_natoms_for_type_sel: bool = False,
        special_shape: str | None = None,
        source_policy: DataRequirementSourcePolicy = "tracked",
    ) -> None:
        self.key = key
        self.ndof = ndof
        self.atomic = atomic
        self.must = must
        self.high_prec = high_prec
        self.type_sel = type_sel
        self.repeat = repeat
        self.default = default
        self.dtype = dtype
        self.output_natoms_for_type_sel = output_natoms_for_type_sel
        self.special_shape = special_shape
        self.source_policy = _check_source_policy(source_policy, must, key)
        self.dict = self.to_dict()

    def to_dict(self) -> dict:
        data = {
            "key": self.key,
            "ndof": self.ndof,
            "atomic": self.atomic,
            "must": self.must,
            "high_prec": self.high_prec,
            "type_sel": self.type_sel,
            "repeat": self.repeat,
            "default": self.default,
            "dtype": self.dtype,
            "output_natoms_for_type_sel": self.output_natoms_for_type_sel,
            "source_policy": self.source_policy,
        }
        if self.special_shape is not None:
            data["special_shape"] = self.special_shape
        return data

    def __getitem__(self, key: str) -> Any:
        if key not in self.dict:
            raise KeyError(key)
        return self.dict[key]

    def __eq__(self, value: object, /) -> bool:
        if not isinstance(value, DataRequirementItem):
            return False
        return self.dict == value.dict

    def __repr__(self) -> str:
        return f"DataRequirementItem({self.dict})"


def has_data_requirement(requirements: Iterable[DataRequirementItem], key: str) -> bool:
    """Return whether a collection requests data identified by ``key``.

    Consumers should use requirement items as the contract with losses instead
    of reinterpreting loss-specific configuration such as prefactors.
    """
    return any(item.key == key for item in requirements)


def min_pair_dist_requirement(min_pair_dist: float) -> DataRequirementItem | None:
    """
    Build the frame-filter requirement of a dataset's ``min_pair_dist``.

    Parameters
    ----------
    min_pair_dist : float
        The ``training_data.min_pair_dist`` value, a distance in Å. Zero or
        less leaves the dataset unfiltered.

    Returns
    -------
    DataRequirementItem or None
        The requirement of the derived ``pair_margin`` field, or None when no
        filter applies.
    """
    if min_pair_dist <= 0.0:
        return None
    # The default carries the filter distance in Å. The field holds each frame's
    # margin against that distance, a dimensionless ratio the filter compares
    # against one.
    return DataRequirementItem(
        "pair_margin",
        1,
        atomic=False,
        must=False,
        high_prec=False,
        default=min_pair_dist,
        source_policy="derived",
    )
