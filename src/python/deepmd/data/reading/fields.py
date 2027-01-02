# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source fields, physical axes and availability declarations."""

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
    Any,
    ClassVar,
    Literal,
)

import numpy as np

from deepmd.atomistic.pair_distance import (
    compute_min_pair_margin_batch,
)
from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    VIRIAL,
    QuantitySpec,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.files.arrays import (
    DPPath,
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
    def source_quantity(self) -> QuantitySpec:
        """Resolve structured axes before converting stored rows to training channels."""
        if self.special_shape == "hessian":
            return QuantitySpec(("atom", "xyz", "atom", "xyz"), "eV/Å²")
        if self.special_shape == "frame_major":
            return QuantitySpec(("point", self.ndof))
        if self.quantity is not None:
            return self.quantity
        name = self.source or self.key
        if self.atomic:
            if name == "force" and self.ndof == 3:
                return FORCE
            if name == "force_mag" and self.ndof == 3:
                return MAGNETIC_FORCE
            if name in {"atom_virial", "atomic_virial"} and self.ndof == 9:
                return QuantitySpec(("atom", "xyz", "xyz"), "eV")
            return QuantitySpec(("atom", self.ndof))
        if name == "energy" and self.ndof == 1:
            return ENERGY
        if name == "virial" and self.ndof == 9:
            return VIRIAL
        return QuantitySpec((self.ndof,))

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


ATOM_ENER_COEFF = DataRequirementItem(
    "atom_ener_coeff",
    1,
    atomic=True,
    default=1.0,
    source_policy="default",
    quantity=QuantitySpec(("atom",), "1"),
)
ATOMIC_WEIGHT = DataRequirementItem(
    "atomic_weight",
    1,
    atomic=True,
    default=1.0,
    source_policy="default",
    quantity=QuantitySpec(("atom",), "1"),
)
FORCE_WEIGHT = QuantitySpec(("atom",), "1")


def energy_auxiliaries(
    *,
    weighted_force: bool,
    default_weight: bool,
    generalized: int,
    weighted_energy: bool,
) -> list[DataRequirementItem]:
    """Declare source columns for the active projections of energy and force."""
    fields = []
    if weighted_force:
        fields.append(
            DataRequirementItem(
                "atom_pref",
                1,
                atomic=True,
                repeat=3,
                default=1.0,
                source_policy="default" if default_weight else "tracked",
                quantity=FORCE_WEIGHT,
            )
        )
    if generalized:
        fields.append(
            DataRequirementItem(
                "drdq",
                3 * generalized,
                atomic=True,
                quantity=QuantitySpec(("atom", "xyz", generalized)),
            )
        )
    if weighted_energy:
        fields.append(ATOM_ENER_COEFF)
    return fields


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


def assign_pair_margin(
    batch: dict[str, Any],
    requirement: DataRequirementItem,
    *,
    coord: np.ndarray | None,
    types: np.ndarray | None,
    boxes: np.ndarray | None,
    n_node: np.ndarray | None = None,
) -> None:
    """Derive the per-frame filter margin from a reader's selected geometry."""
    if not isinstance(coord, np.ndarray) or not isinstance(types, np.ndarray):
        batch.pop("pair_margin", None)
        batch["find_pair_margin"] = np.float32(0)
        return
    margins = compute_min_pair_margin_batch(
        coord,
        boxes,
        types,
        float(requirement.default),
        n_node=n_node,
        screened=True,
    )
    batch["pair_margin"] = margins.reshape(-1, 1).astype(
        requirement.resolved_dtype, copy=False
    )
    batch["find_pair_margin"] = np.float32(1)


def pair_margin_frame_mask(
    batch: dict[str, Any],
    enabled: bool,
) -> np.ndarray | None:
    """Mark the frames of a batch whose atom pairs all clear their window.

    The margin already includes the distance threshold. A pair exactly
    at its threshold is admissible.

    Parameters
    ----------
    batch : dict[str, Any]
        Normalized NumPy batch carrying the derived `pair_margin` field,
        which holds each frame's margin against the filter distance.
    enabled : bool
        Whether the pair-clearance filter is configured for this data.

    Returns
    -------
    np.ndarray or None
        Boolean mask with shape (nframes,), or None when the filter is
        disabled.

    Raises
    ------
    RuntimeError
        If the batch carries a placeholder instead of a derived margin,
        which would otherwise accept every frame silently.
    """
    if not enabled:
        return None
    if not batch.get("find_pair_margin", False):
        raise RuntimeError(
            "The pair-clearance filter is enabled, but the data source did not "
            "derive the pair margin of the batch."
        )
    return batch["pair_margin"].reshape(-1) >= 1.0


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


def check_type_map_consistency(type_maps: Sequence[list[str] | None]) -> list[str]:
    """Return the longest mutually consistent type map."""
    result: list[str] = []
    for type_map in type_maps:
        if type_map is None:
            continue
        for index, (first, other) in enumerate(zip(result, type_map, strict=False)):
            if first != other:
                raise RuntimeError(
                    f"Type index {index} maps to both {first!r} and {other!r}. "
                    "Pass dataset paths with a common model.type_map to remap elements."
                )
        if len(type_map) > len(result):
            result = list(type_map)
    return result
