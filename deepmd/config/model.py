# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model defaults, aliases and checks shared by builders and argument schemas."""

from collections.abc import (
    Iterator,
)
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


def descriptor_leaves(descriptor: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield the configurations that own descriptor-local options."""
    if descriptor.get("type") == "hybrid":
        for child in descriptor["list"]:
            yield from descriptor_leaves(child)
    else:
        yield descriptor


def protect_grid_centers(descriptor: dict[str, Any]) -> None:
    """Keep inverse distances finite when a query coincides with an atom.

    All blocks in a hybrid share one protection distance. A positive value
    on one block also supplies the default for its siblings.
    """
    from deepmd.dpmodel.spin import (
        env_protection_descriptors,
    )

    blocks = list(env_protection_descriptors(descriptor))
    explicit = {
        block["env_protection"] for block in blocks if block.get("env_protection")
    }
    if len(explicit) > 1:
        raise ValueError("Density descriptor blocks must use the same env_protection.")
    protection = next(iter(explicit), 1e-6)
    for block in blocks:
        block["env_protection"] = protection


def validate_descriptors(model: dict[str, Any]) -> None:
    """Check descriptor constraints on the leaves of a normalized model."""
    from deepmd.dpmodel.descriptor.base_descriptor import (
        BaseDescriptor,
    )

    for child in model.get("models", ()):
        validate_descriptors(child)
    descriptor = model.get("descriptor")
    if not isinstance(descriptor, dict):
        return
    for leaf in descriptor_leaves(descriptor):
        cls = BaseDescriptor.find_class_by_type(leaf.get("type"))
        if cls is not None:
            cls.validate_config(leaf)


def resolve_property_model(model: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve an invariant property head when the descriptor supplies defaults.

    The property and energy tasks share the descriptor contact statistics.
    Only the energy model adds a pair potential. Explicit fitting settings
    take precedence over the defaults for newly constructed heads.
    """
    fitting = model.get("fitting_net")
    descriptor = model.get("descriptor")
    if not isinstance(fitting, dict) or fitting.get("type") != "property":
        return None
    if not isinstance(descriptor, dict):
        return None
    model_type = str(model.get("type", "standard")).lower()
    family = str(descriptor.get("type", model.get("type", ""))).lower()
    if model_type in ("dpa4", "sezm") and family not in ("dpa4", "sezm"):
        raise ValueError(f"Model type {model_type!r} requires a DPA4 descriptor.")
    from deepmd.dpmodel.descriptor.base_descriptor import (
        BaseDescriptor,
    )

    desc_cls = BaseDescriptor.find_class_by_type(family)
    if desc_cls is None:
        return None
    defaults = desc_cls.property_head_defaults(descriptor)
    if defaults is None:
        return None
    if model_type not in ("standard", "dpa4", "sezm"):
        raise ValueError(
            "A graph property requires a descriptor and a property fitting."
        )
    method = str(model.get("bridging_method", "none")).lower()
    if method not in ("none", "", "nlh"):
        raise ValueError("A graph property accepts bridging_method 'nlh' or 'none'.")
    if model.get("spin") is not None:
        raise ValueError("A graph property does not support spin.")
    if fitting.get("vacuum_ref") or "energy" in (model.get("preset_out_bias") or {}):
        raise ValueError("A graph property cannot use vacuum energy or an energy bias.")
    if fitting.get("task_dim", 1) < 1:
        raise ValueError("A property model requires task_dim >= 1.")
    # A normalized branch already owns all of its explicit and default
    # settings. In particular a stored width must survive reconstruction.
    if (
        model_type == "standard"
        and "type" in descriptor
        and {"precision", "neuron", *defaults} <= fitting.keys()
    ):
        return None
    head = {"precision": descriptor.get("precision", "float32"), **defaults, **fitting}
    if NEURON_ALIAS in fitting and "neuron" not in fitting:
        head["neuron"] = head.pop(NEURON_ALIAS)
    head.setdefault("neuron", list(DEFAULT_PROPERTY_NEURON))
    return {
        **model,
        "type": "standard",
        "descriptor": {"type": family, **descriptor},
        "fitting_net": head,
    }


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
