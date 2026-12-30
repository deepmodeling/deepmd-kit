# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model defaults, aliases and checks shared by builders and argument schemas."""

from collections.abc import (
    Iterator,
)
from typing import (
    Any,
)

DEFAULT_STAT_NBATCH = 10
DEFAULT_STAT_PROTECT = 1e-2
DEFAULT_SPIN_SCHEME = "deepspin"
DEFAULT_SMIN_ALPHA = 0.1
DEFAULT_INNER_MODE = "zbl"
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
DPA4_TYPES = ("dpa4", *DESCRIPTOR_TYPE_ALIASES["dpa4"])
DPA4_DESCRIPTOR_TYPES = (*DPA4_TYPES, "dpa4c", *DESCRIPTOR_TYPE_ALIASES["dpa4c"])
DPA4_FITTINGS = ("dpa4_ener", *FITTING_TYPE_ALIASES["dpa4_ener"], "property")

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
        "data_stat_nbatch": DEFAULT_STAT_NBATCH,
        "data_stat_protect": DEFAULT_STAT_PROTECT,
        "data_bias_nsample": 10,
        "preset_out_bias": None,
        "task": None,
        "model_branch_alias": [],
        "info": {},
    }


def descriptor_leaves(descriptor: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield the configurations that own descriptor-local options."""
    if descriptor.get("type") == "hybrid":
        for child in descriptor["list"]:
            yield from descriptor_leaves(child)
    else:
        yield descriptor


def env_protection_descriptors(
    descriptor: dict[str, Any], inherited_protection: float | None = None
) -> Iterator[dict[str, Any]]:
    """Yield leaf configurations that use environment-matrix protection.

    DPA4-family descriptors regularize their geometry with ``eps`` instead of
    an environment matrix. Hybrid-level protection is moved to the children
    that consume it, without forwarding that option to DPA4. A child's own
    value takes precedence over the value inherited from its parent.
    """
    kind = descriptor["type"].lower()
    if kind == "hybrid":
        protection = descriptor.pop("env_protection", inherited_protection)
        for child in descriptor["list"]:
            yield from env_protection_descriptors(child, protection)
    elif kind not in DPA4_DESCRIPTOR_TYPES:
        if inherited_protection is not None:
            descriptor.setdefault("env_protection", inherited_protection)
        yield descriptor


def protect_grid_centers(descriptor: dict[str, Any]) -> None:
    """Keep inverse distances finite when a query coincides with an atom.

    All blocks in a hybrid share one protection distance. A positive value
    on one block also supplies the default for its siblings.
    """
    blocks = list(env_protection_descriptors(descriptor))
    explicit = {
        block["env_protection"] for block in blocks if block.get("env_protection")
    }
    if len(explicit) > 1:
        raise ValueError("Density descriptor blocks must use the same env_protection.")
    protection = next(iter(explicit), 1e-6)
    for block in blocks:
        block["env_protection"] = protection


def has_bridging(data: dict) -> bool:
    """Return whether the model requests a short-range bridge."""
    return str(data.get("bridging_method", "none")).lower() not in ("none", "")


def validate_srtab(data: dict) -> None:
    """Require a standalone switch for a short-range tabulated potential."""
    if data.get("type") == "linear_ener":
        if "use_srtab" in data or any(
            "use_srtab" in child for child in data.get("models", ())
        ):
            raise NotImplementedError(
                "`use_srtab` switching is not supported on linear_ener or its "
                "sub-models. An additive table is a separate `pairtab` sub-model."
            )
    elif "use_srtab" in data and ("spin" in data or has_bridging(data)):
        raise NotImplementedError(
            "`use_srtab` switching cannot be combined with spin or bridging_method."
        )
