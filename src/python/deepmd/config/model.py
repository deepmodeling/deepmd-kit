# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model defaults, aliases and checks shared by builders and argument schemas."""

from collections.abc import (
    Iterator,
    Mapping,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

from deepmd.components import (
    DPA4_DESCRIPTOR_TYPES,
    DPA4_ENERGY_FITTINGS,
    DPA4_TYPES,
)
from deepmd.dpmodel.elements.type_map import (
    validate_type_map,
)
from deepmd.dpmodel.precision import (
    validate_model_precision,
)
from deepmd.dpmodel.spin import (
    DEFAULT_SPIN_SCHEME,
    parse_spin_scheme,
)
from deepmd.dpmodel.stats import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.numeric import (
    is_finite_number,
)

DEFAULT_STAT_NBATCH = 10
NEURON_ALIAS = "n_neuron"
LINEAR_MODEL_TYPES = ("standard", "dpa4", "pairtab", "inner_potential")
SRTAB_OPTIONS = ("use_srtab", "smin_alpha", "sw_rmin", "sw_rmax")
LINEAR_PARENT_OPTIONS = ("spin", *SRTAB_OPTIONS)
TASK_OPTIONS = ("data_stat_nbatch", "finetune_head", "task", "model_branch_alias")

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
        "preset_out_bias": None,
        "task": None,
        "model_branch_alias": [],
    }


def resolve_task_options(branch: dict) -> None:
    """Lift task settings from the unique learned term before selecting its source."""
    if branch.get("type") != "linear_ener":
        return
    defaults = learned_model_defaults()
    children = branch.get("models", ())
    learned = [child for child in children if "descriptor" in child]
    for index, child in enumerate(children):
        # A normalized analytical term can carry the unused fitting default.
        if (
            "descriptor" not in child
            and child.get("data_stat_protect") == defaults["data_stat_protect"]
        ):
            del child["data_stat_protect"]
        for key in TASK_OPTIONS:
            if key not in child:
                continue
            value = child.pop(key)
            if key in defaults and value == defaults[key]:
                continue
            if (
                len(learned) != 1
                or child is not learned[0]
                or (key in branch and branch[key] != value)
            ):
                raise ValueError(
                    f"Invalid linear_ener.models[{index}].{key}={value!r}. "
                    f"Set {key} once on the task."
                )
            branch[key] = value


def fitting_type_of(data: dict[str, Any]) -> str:
    """Return the fitting component name declared or implied by a model config."""
    default = "dpa4_ener" if data.get("type") in DPA4_TYPES else "ener"
    fitting = data.get("fitting_net")
    if isinstance(fitting, dict) and fitting.get("type") is not None:
        return fitting["type"]
    return default


def owns_vacuum_reference(data: dict[str, Any]) -> bool:
    """A DPA4 term with its dedicated energy head owns its isolated-atom reference."""
    return (
        data["descriptor"].get("type") in DPA4_TYPES
        and fitting_type_of(data) in DPA4_ENERGY_FITTINGS
    )


def fitting_output_kind(
    tag: str | None, *, fitting_base: type | None = None
) -> str | None:
    """Read the output declared in the caller's component registry."""
    if fitting_base is not None:
        component = fitting_base.find_class_by_type(tag)
        return getattr(component, "output_kind", None)
    if tag is None:
        return None
    from deepmd.config.arguments.fitting import (
        fitting_args_plugin,
    )
    from deepmd.dpmodel.registry import (
        installed_component,
    )

    canonical = fitting_args_plugin.canonical_name(tag)
    if canonical is not None:
        return "ener" if canonical in DPA4_ENERGY_FITTINGS else canonical
    declaration = installed_component("fitting", tag)
    if declaration is None:
        return None
    return getattr(declaration.constructor, "output_kind", None)


def validate_interaction_output(data: dict, output: str | None) -> None:
    """Check energy-only interactions against the declared output of a known fitting."""
    if output not in (None, "ener"):
        if data.get("long_range") is not None:
            raise ValueError(
                "A long-range module requires an energy fitting with an extensive, "
                f"differentiable scalar energy output, got {output!r}."
            )
        if output != "property" and has_bridging(data):
            raise ValueError(
                f"bridging_method requires an energy or property fitting, got {output!r}."
            )


def _check_floor(options: dict, field: str) -> None:
    value = options.get(field, 0.0)
    if not is_finite_number(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative, got {value!r}.")


def validate_model_input(data: dict) -> None:
    """Check user-supplied settings on the model and each constituent term."""
    for part in (data, *data.get("models", ())):
        if "lora" in part:
            raise NotImplementedError("`lora` is not supported.")
        if "type_map" in part:
            validate_type_map(part["type_map"])
        _check_floor(part, "data_stat_protect")
        for leaf in descriptor_leaves(part.get("descriptor", {})):
            _check_floor(leaf, "env_protection")


def validate_component_precisions(data: dict) -> None:
    """Validate each explicit parameter dtype before model arrays are allocated."""
    for descriptor in descriptor_leaves(data["descriptor"]):
        if "precision" in descriptor:
            validate_model_precision(descriptor["precision"])
    fitting = data.get("fitting_net", {})
    if "precision" in fitting:
        validate_model_precision(fitting["precision"])
    charge_net = (data.get("long_range") or {}).get("charge_net") or {}
    if "precision" in charge_net:
        validate_model_precision(charge_net["precision"])


def descriptor_leaves(descriptor: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield the configurations that own descriptor-local options."""
    if not isinstance(descriptor, dict):
        raise ValueError(f"Expected a descriptor mapping, got {descriptor!r}.")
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
        _check_floor(descriptor, "env_protection")
        protection = descriptor.pop("env_protection", inherited_protection)
        for child in descriptor["list"]:
            yield from env_protection_descriptors(child, protection)
    elif kind not in DPA4_DESCRIPTOR_TYPES:
        if inherited_protection is not None:
            descriptor.setdefault("env_protection", inherited_protection)
        yield descriptor


def resolve_spin_protection(
    model: Mapping[str, Any], recorded: Mapping[str, Any] | None = None
) -> None:
    """Resolve the distance offset before generic descriptor defaults are applied.

    A zero moment places a magnetic site on its parent. Restart preserves
    each leaf's recorded offset, including an explicit zero.
    """
    spin = model.get("spin")
    descriptor = model.get("descriptor")
    if (
        not isinstance(spin, Mapping)
        or parse_spin_scheme(spin.get("scheme", DEFAULT_SPIN_SCHEME)) is not None
        or not isinstance(descriptor, dict)
        or "type" not in descriptor
    ):
        return
    archived = recorded.get("descriptor") if recorded else None
    saved = (
        env_protection_descriptors(deepcopy(archived))
        if isinstance(archived, dict) and "type" in archived
        else iter(())
    )
    for leaf in env_protection_descriptors(descriptor):
        prior = next(saved, {})
        leaf.setdefault("env_protection", prior.get("env_protection", 1e-6))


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
        return
    if "use_srtab" not in data:
        return
    if "spin" in data or has_bridging(data):
        raise NotImplementedError(
            "`use_srtab` switching cannot be combined with spin or bridging_method."
        )
    if data.get("long_range") is not None:
        raise NotImplementedError("Remove long_range when using use_srtab.")
    fitting_type = fitting_type_of(data)
    if fitting_type != "ener":
        raise ValueError(
            f"use_srtab requires fitting_net.type='ener', got {fitting_type!r}."
        )
    for field in ("sw_rmin", "sw_rmax"):
        if field not in data:
            raise ValueError(f"use_srtab requires {field}.")


def validate_linear_sharing(data: dict) -> None:
    """Only an empty shared dictionary in a stored composition is inert."""
    if "shared_dict" in data and data["shared_dict"] != {}:
        raise NotImplementedError(
            "Only multi-task models support shared_dict. "
            "Define each linear_ener component inline."
        )


def validate_linear_model(data: dict) -> None:
    """Check the composition before binding any descriptors or pair tables."""
    validate_linear_sharing(data)
    if data.get("long_range") is not None:
        raise ValueError("Set `long_range` on a learned linear_ener sub-model.")
    for child in data["models"]:
        kind = child.get("type", "standard")
        if kind not in LINEAR_MODEL_TYPES and kind not in DPA4_TYPES:
            raise ValueError(
                f"Unknown linear_ener sub-model {kind!r}. Choose from {LINEAR_MODEL_TYPES}."
            )
        if has_bridging(child):
            raise ValueError(
                "`bridging_method` is not supported on a linear_ener sub-model. "
                "Add an `inner_potential` child to the composition."
            )
        for option in LINEAR_PARENT_OPTIONS:
            if child.get(option) is not None:
                raise NotImplementedError(
                    f"`{option}` is not supported on a linear_ener sub-model."
                )
