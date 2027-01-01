# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    field,
)
from numbers import (
    Real,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.components import (
    DESCRIPTOR_TYPE_ALIASES,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

DEFAULT_SPIN_SCHEME = "deepspin"
_SPIN_MODES = {"native:soc": "orbit", "native:nonsoc": "exchange", "deepspin": None}
_SPIN_ALIASES = {
    "native": "native:soc",
    "native:orbit": "native:soc",
    "native:exchange": "native:nonsoc",
}


def validate_spin_mode(mode: str) -> str:
    """Validate the internal native interaction mode used in model records."""
    if mode not in {"exchange", "orbit"}:
        raise ValueError(f"spin_mode must be exchange or orbit, got {mode!r}.")
    return mode


def virtual_type_map(type_map: list[str]) -> list[str]:
    """List physical types followed by their DeepSpin partners in the same order."""
    return type_map + [name + "_spin" for name in type_map]


def _canonical_spin_scheme(scheme: str) -> str:
    """Resolve the reference calculation's spin symmetry to its public name."""
    name = str(scheme).lower()
    name = _SPIN_ALIASES.get(name, name)
    if name not in _SPIN_MODES:
        raise ValueError(
            f"Unknown spin scheme {scheme!r}. Expected deepspin, native:soc "
            "or native:nonsoc."
        )
    return name


def parse_spin_scheme(scheme: str) -> str | None:
    """Return the native interaction mode, or None for virtual-atom DeepSpin."""
    return _SPIN_MODES[_canonical_spin_scheme(scheme)]


def normalize_spin_scheme(model: dict[str, Any]) -> None:
    """Canonicalize the spin scheme in a task without changing a borrowed spin block."""
    spin = model.get("spin")
    if isinstance(spin, dict) and "scheme" in spin:
        scheme = _canonical_spin_scheme(spin["scheme"])
        if scheme != spin["scheme"]:
            model["spin"] = {**spin, "scheme": scheme}


def virtual_neighbor_slots(kind: str, sel: list[int], ntypes: int) -> list[int]:
    """Expand a real-species SE-A quota to include the corresponding virtual types."""
    if kind in ("se_e2_a", *DESCRIPTOR_TYPE_ALIASES["se_e2_a"]) and len(sel) == ntypes:
        return sel * 2
    return sel


def normalize_spin_use_spin(use_spin: list, type_map: list[str]) -> list[bool]:
    """Normalize ``use_spin`` to a per-type boolean list.

    Three equivalent forms are accepted: a per-type boolean list, a list of
    magnetic type indices, or a list of magnetic element symbols. The index
    and symbol forms are expanded against ``type_map``, so a large type map
    only needs its magnetic species named. Pure: the inputs are not
    modified.

    Parameters
    ----------
    use_spin : list
        The ``spin.use_spin`` configuration value, in any of the three
        accepted forms.
    type_map : list[str]
        The model's type map, defining the per-type order and (for the
        symbol form) the element names.

    Returns
    -------
    list[bool]
        The per-type boolean form, of length ``len(type_map)``.

    Raises
    ------
    ValueError
        If the entries are heterogeneous, unknown or outside the type map.
    """
    ntypes = len(type_map)
    if use_spin and all(isinstance(v, (bool, np.bool_)) for v in use_spin):
        if len(use_spin) != ntypes:
            raise ValueError(
                f"spin.use_spin needs {ntypes} booleans, got {len(use_spin)}."
            )
        return [bool(v) for v in use_spin]
    if all(isinstance(v, str) for v in use_spin):
        unknown = [name for name in use_spin if name not in type_map]
        if unknown:
            raise ValueError(
                f"spin.use_spin references element(s) {unknown} absent from type_map."
            )
        return [name in use_spin for name in type_map]
    if not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in use_spin
    ):
        raise ValueError(
            "spin.use_spin must contain only booleans, type indices or element names."
        )
    if any(v < 0 or v >= ntypes for v in use_spin):
        raise ValueError(
            f"spin.use_spin indices must be in [0, {ntypes}), got {use_spin}."
        )
    return [i in use_spin for i in range(ntypes)]


@dataclass(frozen=True)
class SpinSelection:
    """Configuration-derived spin state that is independent of learned weights."""

    mode: str | None
    elements: frozenset[str]
    virtual_scale: tuple[float, ...] | None
    # Restart compares effective offsets. The model retains the supplied
    # values for nonmagnetic elements in its portable record.
    spin: "Spin" = field(compare=False, repr=False)

    def mask(self, type_map: list[str]) -> list[bool]:
        """Select magnetic elements in a component's own type order."""
        return [name in self.elements for name in type_map]


def spin_selection(model_config: Mapping[str, Any]) -> SpinSelection | None:
    """Resolve the spin scheme, magnetic elements and effective virtual offsets."""
    config = model_config.get("spin")
    if not isinstance(config, Mapping):
        return None
    mode = parse_spin_scheme(config.get("scheme", DEFAULT_SPIN_SCHEME))
    types = model_config["type_map"]
    mask = normalize_spin_use_spin(config["use_spin"], types)
    elements = frozenset(t for t, active in zip(types, mask, strict=True) if active)
    spin = Spin(mask, config.get("virtual_scale") if mode is None else None)
    offsets = spin.virtual_scale_mask
    scale = tuple(offsets.tolist()) if offsets is not None else None
    return SpinSelection(mode, elements, scale, spin)


def _expand_virtual_scale(
    use_spin: list[bool], virtual_scale: list[float] | float
) -> np.ndarray:
    """Expand scalar, per-type or magnetic-only scales in physical type order."""
    ntypes = len(use_spin)
    values = virtual_scale if isinstance(virtual_scale, list) else [virtual_scale]
    if not all(
        isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)
        for value in values
    ):
        raise ValueError(f"Expected finite real virtual scales, got {virtual_scale!r}.")
    if not isinstance(virtual_scale, list):
        return np.full(ntypes, virtual_scale, dtype=GLOBAL_NP_FLOAT_PRECISION)
    if len(virtual_scale) == ntypes:
        return np.asarray(virtual_scale, dtype=GLOBAL_NP_FLOAT_PRECISION)
    magnetic = sum(use_spin)
    if len(virtual_scale) != magnetic:
        raise ValueError(
            f"Expected {ntypes} physical or {magnetic} magnetic virtual scales, "
            f"got {len(virtual_scale)}."
        )
    expanded = np.zeros(ntypes, dtype=GLOBAL_NP_FLOAT_PRECISION)
    expanded[use_spin] = virtual_scale
    return expanded


class Spin:
    """Magnetic types and optional DeepSpin displacement scales.

    Native spin uses only real atom types. DeepSpin assigns virtual type
    t + ntypes to each real type t and excludes the placeholder sites of
    nonmagnetic types.

    Parameters
    ----------
    use_spin
        One magnetic activity flag per physical type.
    virtual_scale
        Multiply the spin vector by this scale to obtain the virtual-site
        displacement in Å. Supply a scalar, one value per physical type,
        or one per magnetic type in type-map order. Model records retain
        all supplied values, including those on nonmagnetic types.
    """

    def __init__(
        self,
        use_spin: list[bool],
        virtual_scale: list[float] | float | None = None,
    ) -> None:
        self.ntypes_real = len(use_spin)
        self.ntypes_spin = use_spin.count(True)
        self.use_spin = np.array(use_spin, dtype=bool)
        self.spin_mask = self.use_spin.astype(np.int64)
        if virtual_scale is None:
            self.virtual_scale = None
            self.virtual_scale_mask = None
        else:
            self.virtual_scale = _expand_virtual_scale(use_spin, virtual_scale)
            self.virtual_scale_mask = self.virtual_scale * self.use_spin

    def remap(self, source: list[str], target: list[str]) -> "Spin":
        """Keep magnetic activity and displacement scales attached to elements."""
        indices = [source.index(name) for name in target]
        scale = self.virtual_scale
        return Spin(
            use_spin=self.use_spin[indices].tolist(),
            virtual_scale=None if scale is None else scale[indices].tolist(),
        )

    @staticmethod
    def _require_virtual_scale(value: np.ndarray | None) -> np.ndarray:
        if value is None:
            raise ValueError("DeepSpin requires spin.virtual_scale.")
        return value

    def get_ntypes_real(self) -> int:
        """Returns the number of real atom types."""
        return self.ntypes_real

    def get_ntypes_spin(self) -> int:
        """Returns the number of atom types which contain spin."""
        return self.ntypes_spin

    def get_ntypes_real_and_spin(self) -> int:
        """Count real types and magnetic partners, excluding placeholders."""
        return self.ntypes_real + self.ntypes_spin

    def get_ntypes_input(self) -> int:
        """Count DeepSpin input types, including nonmagnetic placeholders."""
        return 2 * self.ntypes_real

    def get_use_spin(self) -> np.ndarray:
        """Return the boolean magnetic mask in physical type order."""
        return self.use_spin

    def get_virtual_scale(self) -> np.ndarray:
        """Return the displacement scale for each physical type."""
        return self._require_virtual_scale(self.virtual_scale)

    def _placeholder_types(self) -> list[int]:
        """Return virtual type IDs paired with nonmagnetic atoms."""
        return (np.flatnonzero(~self.use_spin) + self.ntypes_real).tolist()

    def get_pair_exclude_types(
        self, exclude_types: Sequence[Sequence[int]] | None = None
    ) -> list[list[int]]:
        """Exclude every pair involving a placeholder, then append user pairs."""
        pairs = [
            [site, other]
            for site in self._placeholder_types()
            for other in range(self.get_ntypes_input())
        ]
        if exclude_types is not None:
            pairs.extend([first, second] for first, second in exclude_types)
        return pairs

    def get_atom_exclude_types(
        self, exclude_types: list[int] | None = None
    ) -> list[int]:
        """Omit all virtual sites and any excluded physical types from fitting."""
        virtual = range(self.ntypes_real, self.get_ntypes_input())
        return list(dict.fromkeys([*virtual, *(exclude_types or [])]))

    def get_atom_exclude_types_placeholder(
        self, exclude_types: list[int] | None = None
    ) -> list[int]:
        """Exclude placeholders and any additional types from atomic outputs."""
        return list(dict.fromkeys([*self._placeholder_types(), *(exclude_types or [])]))

    def get_spin_mask(self) -> np.ndarray:
        """
        Return the spin mask of shape [ntypes],
        with spin types being 1, and non-spin types being 0.
        """
        return self.spin_mask

    def get_virtual_scale_mask(self) -> np.ndarray:
        """
        Return the virtual scale mask of shape [ntypes],
        with spin types being its virtual scale, and non-spin types being 0.
        """
        return self._require_virtual_scale(self.virtual_scale_mask)

    def serialize(
        self,
    ) -> dict:
        return {
            "use_spin": self.use_spin.tolist(),
            "virtual_scale": (
                None if self.virtual_scale is None else self.virtual_scale.tolist()
            ),
        }

    @classmethod
    def deserialize(
        cls,
        data: dict,
    ) -> "Spin":
        return cls(**data)
