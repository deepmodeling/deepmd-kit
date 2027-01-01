# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model families, component names and input field aliases."""

from typing import (
    Any,
)

# The model type and its descriptor use the same DPA4 family names.
DESCRIPTOR_TYPE_ALIASES = {
    "se_e2_a": ("se_a",),
    "dpa4c": ("DPA4C",),
    "dpa4": ("DPA4", "SeZM", "sezm"),
    "se_e3": ("se_at", "se_a_3be", "se_t"),
    "se_e2_r": ("se_r",),
    "se_atten": ("dpa1",),
}
FITTING_TYPE_ALIASES = {"dpa4_ener": ("sezm_ener",)}
DPA4_TYPES = ("dpa4", *DESCRIPTOR_TYPE_ALIASES["dpa4"])
DPA4_DESCRIPTOR_TYPES = (*DPA4_TYPES, "dpa4c", *DESCRIPTOR_TYPE_ALIASES["dpa4c"])
DPA4_ENERGY_FITTINGS = ("dpa4_ener", *FITTING_TYPE_ALIASES["dpa4_ener"])

_AXIS_ALIASES = {"axis_neuron": "n_axis_neuron"}
DESCRIPTOR_FIELD_ALIASES = {
    "se_e2_a": _AXIS_ALIASES,
    "se_atten": {**_AXIS_ALIASES, "smooth_type_embedding": "smooth_type_embdding"},
    "se_atten_v2": _AXIS_ALIASES,
    "dpa2": {"add_tebd_to_repinit_out": "repformer_add_type_ebd_to_seq"},
    "dpa4": {"mixing_layers": "so2_layers"},
}
REPFLOW_FIELD_ALIASES = {
    "edge_init_use_dist": "edge_use_dist",
    "use_exp_switch": "use_env_envelope",
}

NEURON_ALIAS = "n_neuron"
_NEURON_ALIASES = {"neuron": NEURON_ALIAS}
FITTING_FIELD_ALIASES = {
    "density": _NEURON_ALIASES,
    "ener": _NEURON_ALIASES,
    "dpa4_ener": _NEURON_ALIASES,
    "population": _NEURON_ALIASES,
    "property": _NEURON_ALIASES,
    "polar": _NEURON_ALIASES,
    "dipole": _NEURON_ALIASES,
}


def canonical_descriptor_type(tag: str) -> str:
    """Resolve built-in descriptor aliases and preserve other registered names."""
    for name, aliases in DESCRIPTOR_TYPE_ALIASES.items():
        if tag in aliases:
            return name
    return tag


def model_components(data: dict) -> tuple[str, dict | None]:
    """Resolve the model family and descriptor for construction and selection."""
    kind = data.get("type", "standard")
    if kind in DPA4_TYPES:
        return "standard", {"type": "dpa4", **data.get("descriptor", {})}
    return kind, data.get("descriptor")


def j_get_type(data: dict[str, Any], class_name: str) -> str:
    """Read the component tag required for registry selection."""
    if "type" not in data:
        raise KeyError(f"Missing required field 'type' in {class_name}.")
    return data["type"]


def canonical_fields(
    options: dict[str, Any], aliases: dict[str, str]
) -> dict[str, Any]:
    """Resolve aliases before merging explicit fields into a component definition.

    If both spellings are supplied the duplicate remains visible to strict
    argument checking.
    """
    result = options.copy()
    for field, alias in aliases.items():
        if field not in result and alias in result:
            result[field] = result.pop(alias)
    return result
