# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from collections.abc import (
    Mapping,
)
from typing import (
    Any,
    NamedTuple,
)

import numpy as np

from deepmd.components import (
    DESCRIPTOR_TYPE_ALIASES,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

DEFAULT_SPIN_SCHEME = "deepspin"


def is_native_spin_scheme(scheme: str | None) -> bool:
    """Whether a spin scheme belongs to the native family (``native[:mode]``)."""
    return str(scheme).lower().split(":")[0] == "native"


def parse_spin_scheme(scheme: str) -> str | None:
    """Return the native interaction mode, or None for virtual-atom DeepSpin.

    The public names describe how the DFT training labels were generated.
    Keep the internal mode names unchanged for serialized models.
    """
    schemes = {
        "native:soc": "orbit",
        "native:nonsoc": "exchange",
        "native": "orbit",
        "native:orbit": "orbit",
        "native:exchange": "exchange",
        "deepspin": None,
    }
    scheme = str(scheme).lower()
    if scheme not in schemes:
        raise ValueError(
            f"Unknown spin scheme {scheme!r}; expected deepspin, native:soc, "
            "or native:nonsoc (aliases: native, native:orbit, native:exchange)"
        )
    return schemes[scheme]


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


class SpinSelection(NamedTuple):
    """Configuration-derived spin state that is independent of learned weights."""

    mode: str | None
    elements: frozenset[str]
    virtual_scale: tuple[float, ...] | None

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
    scale = None
    if mode is None and config.get("virtual_scale") is not None:
        spin = Spin(mask, config["virtual_scale"])
        scale = tuple(spin.get_virtual_scale_mask().tolist())
    return SpinSelection(mode, elements, scale)


class Spin:
    """Class for spin, mainly processes the spin type-related information.
    Atom types can be split into three kinds:
    1. Real types: real atom species, "Fe", "H", "O", etc.
    2. Spin types: atom species with spin, as virtual atoms in input, "Fe_spin", etc.
    3. Placeholder types: atom species without spin, as placeholders in input without contribution,
    also name "H_spin", "O_spin", etc.
    For any types in 2. or 3., the type index is `ntypes` plus index of its corresponding real type.

    Parameters
    ----------
    use_spin: list[bool]
                A list of boolean values indicating whether to use atomic spin for each atom type.
                True for spin and False for not. List of bool values with shape of [ntypes].
    virtual_scale: list[float], float, optional
                The scaling factor to determine the virtual distance
                between a virtual atom representing spin and its corresponding real atom
                for each atom type with spin. This factor is defined as the virtual distance
                divided by the magnitude of atomic spin for each atom type with spin.
                The virtual coordinate is defined as the real coordinate plus spin * virtual_scale.
                List of float values with shape of [ntypes] or [ntypes_spin] or one single float value for all types,
                only used when use_spin is True for each atom type.
                This is a device of the virtual-atom (deepspin) scheme alone. The native
                scheme creates no virtual atom, so it leaves this unset and the virtual
                scale accessors then raise rather than report a fabricated distance.
    allow_missing_label: bool
                Whether a training system that lacks a ``spin`` data file is admitted by
                filling its per-atom spin with zeros instead of raising. Supported only by
                the SeZM/DPA4 spin model. As a data-loading option it is excluded from
                serialization.
    """

    def __init__(
        self,
        use_spin: list[bool],
        virtual_scale: list[float] | float | None = None,
        allow_missing_label: bool = False,
    ) -> None:
        type_dtype = np.int32
        self.ntypes_real = len(use_spin)
        self.ntypes_spin = use_spin.count(True)
        self.use_spin = np.array(use_spin)
        self.spin_mask = self.use_spin.astype(np.int64)
        self.allow_missing_label = bool(allow_missing_label)
        self.ntypes_real_and_spin = self.ntypes_real + self.ntypes_spin
        self.ntypes_placeholder = self.ntypes_real - self.ntypes_spin
        self.ntypes_input = 2 * self.ntypes_real  # with placeholder for input types
        self.real_type = np.arange(self.ntypes_real, dtype=type_dtype)
        self.spin_type = self.real_type[self.use_spin] + self.ntypes_real
        self.real_and_spin_type = np.concatenate([self.real_type, self.spin_type])
        self.placeholder_type = (
            np.arange(self.ntypes_real, dtype=type_dtype)[~self.use_spin]
            + self.ntypes_real
        )
        self.spin_placeholder_type = (
            np.arange(self.ntypes_real, dtype=type_dtype) + self.ntypes_real
        )
        self.input_type = np.arange(self.ntypes_real * 2, dtype=type_dtype)
        if virtual_scale is None:
            self.virtual_scale = None
            self.virtual_scale_mask = None
        else:
            self.virtual_scale = self._expand_virtual_scale(virtual_scale)
            self.virtual_scale_mask = (self.virtual_scale * self.use_spin).reshape([-1])
        self.pair_exclude_types = []
        self.init_pair_exclude_types_placeholder()
        self.atom_exclude_types_ps = []
        self.init_atom_exclude_types_placeholder_spin()
        self.atom_exclude_types_p = []
        self.init_atom_exclude_types_placeholder()

    def remap(self, source: list[str], target: list[str]) -> "Spin":
        """Keep magnetic activity and displacement scales attached to elements."""
        indices = [source.index(name) for name in target]
        scale = self.virtual_scale
        return Spin(
            use_spin=self.use_spin[indices].tolist(),
            virtual_scale=None if scale is None else scale[indices].tolist(),
            allow_missing_label=self.allow_missing_label,
        )

    def _expand_virtual_scale(self, virtual_scale: list[float] | float) -> np.ndarray:
        """Expand ``virtual_scale`` into one value per real atom type.

        Parameters
        ----------
        virtual_scale : list[float] or float
            One value per real type, one value per magnetic type (scattered
            onto the magnetic types), or a single value shared by all types.

        Returns
        -------
        np.ndarray
            The per-real-type virtual scale, with shape ``(ntypes_real,)``.

        Raises
        ------
        ValueError
            If the list length matches neither the real nor the magnetic type
            count, or if the value is neither a list nor a float.
        """
        if isinstance(virtual_scale, list):
            if len(virtual_scale) == self.ntypes_real:
                expanded = virtual_scale
            elif len(virtual_scale) == self.ntypes_spin:
                expanded = np.zeros(self.ntypes_real, dtype=GLOBAL_NP_FLOAT_PRECISION)
                expanded[self.use_spin] = virtual_scale
            else:
                raise ValueError(
                    f"Invalid length of virtual_scale for spin atoms"
                    f": Expected {self.ntypes_real} or {self.ntypes_spin} but got {len(virtual_scale)}!"
                )
        elif isinstance(virtual_scale, float):
            expanded = [virtual_scale for _ in range(self.ntypes_real)]
        else:
            raise ValueError(f"Invalid virtual scale type: {type(virtual_scale)}")
        return np.asarray(expanded, dtype=GLOBAL_NP_FLOAT_PRECISION)

    @staticmethod
    def _require_virtual_scale(value: np.ndarray | None) -> np.ndarray:
        """Return a virtual-scale table, rejecting an unconfigured one.

        Parameters
        ----------
        value : np.ndarray or None
            The table to return, or None when ``virtual_scale`` was not
            configured.

        Returns
        -------
        np.ndarray
            The table unchanged.

        Raises
        ------
        ValueError
            If the table is absent.
        """
        if value is None:
            raise ValueError(
                "`spin.virtual_scale` is not configured. It is required by the "
                "virtual-atom (deepspin) scheme, which places a virtual atom at "
                "this distance from its real atom; the native scheme has no "
                "virtual atoms and never reads it."
            )
        return value

    def get_ntypes_real(self) -> int:
        """Returns the number of real atom types."""
        return self.ntypes_real

    def get_ntypes_spin(self) -> int:
        """Returns the number of atom types which contain spin."""
        return self.ntypes_spin

    def get_ntypes_real_and_spin(self) -> int:
        """Returns the number of real atom types and types which contain spin."""
        return self.ntypes_real_and_spin

    def get_ntypes_input(self) -> int:
        """Returns the number of double real atom types for input placeholder."""
        return self.ntypes_input

    def get_use_spin(self) -> list[bool]:
        """Returns the list of whether to use spin for each atom type."""
        return self.use_spin

    def get_virtual_scale(self) -> np.ndarray:
        """Returns the list of magnitude of atomic spin for each atom type."""
        return self._require_virtual_scale(self.virtual_scale)

    def init_pair_exclude_types_placeholder(self) -> None:
        """
        Initialize the pair-wise exclusion types for descriptor.
        The placeholder types for those without spin are excluded.
        """
        ti_grid, tj_grid = np.meshgrid(
            self.placeholder_type, self.input_type, indexing="ij"
        )
        self.pair_exclude_types = (
            np.stack((ti_grid, tj_grid), axis=-1).reshape(-1, 2).tolist()
        )

    def init_atom_exclude_types_placeholder_spin(self) -> None:
        """
        Initialize the atom-wise exclusion types for fitting.
        Both the placeholder types and spin types are excluded.
        """
        self.atom_exclude_types_ps = self.spin_placeholder_type.tolist()

    def init_atom_exclude_types_placeholder(self) -> None:
        """
        Initialize the atom-wise exclusion types for fitting.
        The placeholder types for those without spin are excluded.
        """
        self.atom_exclude_types_p = self.placeholder_type.tolist()

    def get_pair_exclude_types(
        self, exclude_types: list[tuple[int, int]] | None = None
    ) -> list[tuple[int, int]]:
        """
        Return the pair-wise exclusion types for descriptor.
        The placeholder types for those without spin are excluded.
        """
        if exclude_types is None:
            return self.pair_exclude_types
        else:
            _exclude_types: list[tuple[int, int]] = copy.deepcopy(
                self.pair_exclude_types
            )
            for tt in exclude_types:
                assert len(tt) == 2
                _exclude_types.append((tt[0], tt[1]))
            return _exclude_types

    def get_atom_exclude_types(
        self, exclude_types: list[int] | None = None
    ) -> list[int]:
        """
        Return the atom-wise exclusion types for fitting before out_def.
        Both the placeholder types and spin types are excluded.
        """
        if exclude_types is None:
            return self.atom_exclude_types_ps
        else:
            _exclude_types: list[int] = copy.deepcopy(self.atom_exclude_types_ps)
            _exclude_types += exclude_types
            _exclude_types = list(set(_exclude_types))
            return _exclude_types

    def get_atom_exclude_types_placeholder(
        self, exclude_types: list[int] | None = None
    ) -> list[int]:
        """
        Return the atom-wise exclusion types for fitting after out_def.
        The placeholder types for those without spin are excluded.
        """
        if exclude_types is None:
            return self.atom_exclude_types_p
        else:
            _exclude_types: list[int] = copy.deepcopy(self.atom_exclude_types_p)
            _exclude_types += exclude_types
            _exclude_types = list(set(_exclude_types))
            return _exclude_types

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
