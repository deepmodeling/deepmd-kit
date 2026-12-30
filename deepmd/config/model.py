# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model defaults and input aliases shared by builders and argument schemas."""

from typing import (
    Any,
)

DEFAULT_PROPERTY_NEURON = (120, 120, 120)
NEURON_ALIAS = "n_neuron"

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

# An alias supplied as a preset override replaces the corresponding canonical
# field. The same names are accepted when the component is supplied in full.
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


def learned_model_defaults() -> dict[str, Any]:
    """Return fresh defaults for options owned by the learned model.

    A linear composition may receive these defaults on both the parent and
    the learned child. Omitted options without a default are absent here.
    """
    return {
        "data_stat_nbatch": 10,
        "data_stat_protect": 1e-2,
        "data_bias_nsample": 10,
        "preset_out_bias": None,
        "task": None,
        "model_branch_alias": [],
        "info": {},
    }
