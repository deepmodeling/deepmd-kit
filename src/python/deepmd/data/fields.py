# SPDX-License-Identifier: LGPL-3.0-or-later
"""Field requirements and source availability shared by data readers."""

from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
)

import numpy as np

from deepmd.dpmodel.charge_state import (
    CHARGE_STATE_WIDTH,
)
from deepmd.dpmodel.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.files.paths import (
    DPPath,
)
from deepmd.quantities import (
    QuantitySpec,
)

if TYPE_CHECKING:
    from deepmd.data.batch import (
        FrameSelection,
    )

DataRequirementSourcePolicy = Literal["tracked", "default", "derived"]


@dataclass(frozen=True)
class DataRequirementItem:
    """The shape, precision and availability contract for a source field.

    Parameters
    ----------
    key
        Field name in the input or label dictionary. The ``hessian`` field
        uses the Cartesian matrix layout. The derived ``pair_margin`` field
        uses its default as the distance threshold in Å and stores the
        dimensionless ratio in the resolved field precision.
    ndof
        Number of components per frame or atom.
    atomic
        Whether the field carries one value per atom within a frame.
    must
        Whether every selected frame must supply this field.
        Optional tracked fields report missing data through ``find_<key>``.
    high_prec
        Use energy precision instead of the default floating-point precision.
    type_sel
        Atom types carrying a selected label.
    repeat
        Each component is repeated consecutively along the last axis.
    default : float or np.ndarray, default=0.
        Fill value for missing observations.
    dtype : np.dtype, optional
        Explicit dtype overriding the precision policy.
    output_natoms_for_type_sel : bool, optional
        Expand selected labels onto the full atom axis.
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
    source : str, optional
        Literal storage name when the batch uses a different field key.
    quantity : QuantitySpec, optional
        Physical axes of the source values before projection onto flat
        training channels.
    """

    key: str
    ndof: int
    atomic: bool = False
    must: bool = False
    high_prec: bool = False
    type_sel: list[int] | None = None
    repeat: int = 1
    default: float | np.ndarray = 0.0
    dtype: np.dtype | None = None
    output_natoms_for_type_sel: bool = False
    special_shape: str | None = None
    source_policy: DataRequirementSourcePolicy = "tracked"
    source: str | None = None
    quantity: QuantitySpec | None = None

    def __post_init__(self) -> None:
        if self.source_policy not in {"tracked", "default", "derived"}:
            raise ValueError(
                "source_policy must be 'tracked', 'default', or 'derived', "
                f"got {self.source_policy!r}"
            )
        if self.key == "hessian" and self.special_shape is None:
            object.__setattr__(self, "special_shape", "hessian")
        if self.key == "pair_margin":
            object.__setattr__(self, "source_policy", "derived")
        elif self.source_policy == "derived":
            raise ValueError(f"Unknown derived field {self.key!r}")
        if self.must and self.source_policy != "tracked":
            raise ValueError(
                f"mandatory data requirement {self.key!r} cannot use "
                f"source_policy={self.source_policy!r}"
            )

    @property
    def resolved_dtype(self) -> np.dtype:
        """Resolve the storage precision of this field for both reader families."""
        if self.dtype is not None:
            return np.dtype(self.dtype)
        return np.dtype(
            GLOBAL_ENER_FLOAT_PRECISION if self.high_prec else GLOBAL_NP_FLOAT_PRECISION
        )

    @property
    def compact(self) -> bool:
        """Whether the output axis contains only atoms of the selected types."""
        return (
            self.atomic
            and self.type_sel is not None
            and not self.output_natoms_for_type_sel
        )


ENERGY_LABEL = DataRequirementItem("energy", 1, high_prec=True)
FORCE_LABEL = DataRequirementItem("force", 3, atomic=True)
VIRIAL_LABEL = DataRequirementItem("virial", 9)
MAGNETIC_FORCE_LABEL = DataRequirementItem("force_mag", 3, atomic=True)
ENERGY_LABELS = (ENERGY_LABEL, FORCE_LABEL, VIRIAL_LABEL)
POPULATION_LABEL = DataRequirementItem(
    "atom_population", 2, atomic=True, must=True, high_prec=True
)
QUERY_GRID = DataRequirementItem(
    "grid", 3, must=True, high_prec=True, special_shape="frame_major"
)
DENSITY_LABEL = DataRequirementItem(
    "density", 1, must=True, high_prec=True, special_shape="frame_major"
)
ATOM_ENER_COEFF = DataRequirementItem(
    "atom_ener_coeff", 1, atomic=True, default=1.0, source_policy="default"
)


def condition_fields(
    *, dim_fparam: int, dim_aparam: int, has_charge_spin: bool, has_spin: bool
) -> tuple[DataRequirementItem, ...]:
    """Describe the model inputs before a workflow applies its missing-data policy."""
    fields = []
    if dim_fparam > 0:
        fields.append(DataRequirementItem("fparam", dim_fparam, must=True))
    if dim_aparam > 0:
        fields.append(DataRequirementItem("aparam", dim_aparam, atomic=True, must=True))
    if has_charge_spin:
        fields.append(
            DataRequirementItem(
                "charge_spin", CHARGE_STATE_WIDTH, must=True, high_prec=True
            )
        )
    if has_spin:
        fields.append(DataRequirementItem("spin", 3, atomic=True, must=True))
    return tuple(fields)


def canonical_data_key(key: str, *, atomic: bool = True) -> str:
    """Resolve atomic label aliases while preserving literal frame field names."""
    if not atomic:
        return key
    if key.startswith("atomic_"):
        return "atom_" + key.removeprefix("atomic_")
    if key.startswith("find_atomic_"):
        return "find_atom_" + key.removeprefix("find_atomic_")
    return key


def source_columns(
    requirements: Mapping[str, DataRequirementItem],
) -> dict[str, tuple[str, ...]]:
    """List source names for each stored field in order of preference.

    A literal frame label takes precedence over an atomic alias. Derived
    fields consume no source column, even when a frame label has their name.
    """
    names = {}
    for key, field in requirements.items():
        if field.source_policy == "derived":
            continue
        sources: tuple[str, ...] = (field.source or key,)
        if field.atomic and key.startswith("atom_"):
            alias = f"atomic_{key[5:]}"
            if alias not in requirements:
                sources += (alias,)
        names[key] = sources
    return names


def frame_point_count(shape: tuple[int, ...], ndof: int, source: DPPath | str) -> int:
    """Read one frame's point axis without reinterpreting component order."""
    if len(shape) not in (1, 2):
        raise ValueError(
            f"The frame-major data {source} must have shape (npoints * ndof,) "
            f"or (npoints, ndof) per frame, got {shape}"
        )
    if (len(shape) == 2 and shape[-1] != ndof) or shape[-1] % ndof:
        raise ValueError(
            f"The data {source} has trailing dimension {shape[-1]} "
            f"incompatible with the declared ndof {ndof}"
        )
    points = shape[0] if len(shape) == 2 else shape[0] // ndof
    if not points:
        raise ValueError(
            f"The frame-major data {source} must contain at least one point per frame"
        )
    return points


def frame_major_extent(
    data: dict[str, Any],
    requirements: Mapping[str, DataRequirementItem],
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
        if requirement.special_shape != "frame_major":
            continue
        if not np.any(data.get(f"find_{key}", False)):
            continue
        shape = np.shape(data[key])
        # A single LMDB record can retain a singleton frame axis.
        if batched or (len(shape) > 1 and shape[0] == 1):
            shape = shape[1:]
        extents[key] = frame_point_count(shape, requirement.ndof, f"{key} in {source}")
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


def availability_requirement_keys(
    requirements: Mapping[str, DataRequirementItem],
) -> tuple[str, ...]:
    """Only optional tracked fields need source-specific availability flags."""
    return tuple(
        sorted(
            key
            for key, requirement in requirements.items()
            if requirement.source_policy == "tracked" and not requirement.must
        )
    )


def validate_atom_types(
    values: np.ndarray, source: str, limit: int | None, *, dtype: type
) -> None:
    """Validate stored indices before conversion to the reader's integer dtype."""
    upper = int(np.iinfo(dtype).max) + 1 if limit is None else limit
    if (
        values.dtype.kind not in "iuf"
        or not np.all((values >= -1) & (values < upper))
        or (values.dtype.kind == "f" and not np.all(values == np.floor(values)))
    ):
        raise ValueError(
            f"{source} must be integer indices equal to -1 or in [0, {upper})."
        )


def validate_stored_types(stored: list[str] | tuple[str, ...], source: str) -> None:
    """Require a distinct nonempty name for each declared source type."""
    if (
        not isinstance(stored, (list, tuple))
        or not stored
        or any(not isinstance(name, str) or not name for name in stored)
        or len(set(stored)) != len(stored)
    ):
        raise ValueError(
            f"Invalid {source}: expected a nonempty list of unique, nonempty element names"
        )


def model_indices_for_source_types(
    source: list[str] | None, target: list[str] | None
) -> np.ndarray | None:
    """Map source element indices to model rows, marking unsupported elements.

    A missing or identical map preserves the stored indices. Negative atom
    types denote vacant slots and never index the source element table.
    """
    if source is None or not target or source == target:
        return None
    return np.asarray(
        [target.index(name) if name in target else -1 for name in source],
        dtype=np.int32,
    )


def expand_atomic_labels(values: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Scatter compact labels onto the full atom axis in source order.

    Values have shape (..., nselected, ndof). The selection has shape
    (natoms,) for a single frame or fixed types, or (nframes, natoms) for
    mixed types. Excluded and unoccupied sites have zero components.
    """
    shape = (*values.shape[:-2], selected.shape[-1], values.shape[-1])
    expanded = np.zeros(shape, dtype=values.dtype)
    if selected.ndim == 1:
        expanded[..., selected, :] = values
    else:
        expanded[selected] = values.reshape(-1, values.shape[-1])
    return expanded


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


class SampledFrameTransform(ABC):
    """Transform a sampled frame, replayable for a nonempty logical draw.

    Prefetchers provide a draw identifier so repeated decoding gives the
    same result. Direct reads without a draw may advance local state.
    ``source_fields`` names stored inputs needed in addition to the task's
    columns and geometry. Leave it unspecified to receive the full record.
    """

    source_fields: ClassVar[frozenset[str] | None] = None

    @abstractmethod
    def for_source(self, index: int) -> "SampledFrameTransform":
        """Bind one native source's random stream in configuration order."""

    @abstractmethod
    def __call__(
        self,
        frame: dict[str, Any],
        frame_index: int,
        *,
        dataset: str = "",
        draw: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """For a nonempty draw, return the same fields in every decoder."""


class DataBatch(dict[str, Any]):
    """Carry source-specific execution context without adding model input fields."""

    def __init__(
        self,
        values: Mapping[str, Any],
        pair_filter_enabled: bool | None = None,
        *,
        per_atom_strides: Mapping[str, int] | None = None,
        selection: "FrameSelection | None" = None,
    ) -> None:
        super().__init__(values)
        self.selection = selection
        self.pair_filter_enabled = pair_filter_enabled
        self.per_atom_strides = per_atom_strides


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
        high_prec=True,
        default=min_pair_dist,
        source_policy="derived",
    )
