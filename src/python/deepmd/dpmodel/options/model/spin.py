# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve spin schemes and magnetic element selections from model options."""

from collections.abc import (
    Mapping,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.composition.models.spin_types import (
    Spin,
    SpinSelection,
)

DEFAULT_SPIN_SCHEME = "deepspin"
_SPIN_MODES = {"native:soc": "orbit", "native:nonsoc": "exchange", "deepspin": None}
_SPIN_ALIASES = {
    "native": "native:soc",
    "native:orbit": "native:soc",
    "native:exchange": "native:nonsoc",
}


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
