# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model defaults, aliases and checks shared by builders and argument schemas."""

import math
import warnings
from collections.abc import (
    Iterator,
    Mapping,
)
from copy import (
    deepcopy,
)
from numbers import (
    Real,
)
from typing import (
    Any,
)

from deepmd.config.task_names import (
    is_reserved_task,
)
from deepmd.dpmodel.definition.names import (
    DPA4_DESCRIPTOR_TYPES,
    DPA4_ENERGY_FITTINGS,
    DPA4_TYPES,
)
from deepmd.dpmodel.definition.precision import (
    validate_model_precision,
)
from deepmd.dpmodel.elements.output_bias import (
    canonical_bias,
    project_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    validate_type_map,
)
from deepmd.dpmodel.options.descriptor.choices import (
    validate_descriptor_options,
)
from deepmd.dpmodel.options.model.experts import (
    validate_moe_configuration,
)
from deepmd.dpmodel.options.model.fitting import (
    check_property_name,
    default_fparam_array,
    fitting_output_kind,
)
from deepmd.dpmodel.options.model.spin import (
    DEFAULT_SPIN_SCHEME,
    parse_spin_scheme,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.tensors.dtypes import (
    is_finite_number,
)

DEFAULT_STAT_NBATCH = 10
LINEAR_MODEL_TYPES = ("standard", "dpa4", "pairtab", "inner_potential")
SRTAB_OPTIONS = ("use_srtab", "smin_alpha", "sw_rmin", "sw_rmax")
LINEAR_PARENT_OPTIONS = ("spin", *SRTAB_OPTIONS)
TASK_OPTIONS = ("data_stat_nbatch", "finetune_head", "task", "model_branch_alias")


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


def resolve_linear_weights(weights: str | list[float], count: int) -> list[float]:
    """Resolve additive coefficients from the selected reduction or explicit weights."""
    if not count:
        raise ValueError("A linear energy model requires at least one component.")
    if isinstance(weights, str):
        if weights == "sum":
            return [1.0] * count
        if weights == "mean":
            return [1.0 / count] * count
    elif isinstance(weights, list) and len(weights) == count:
        for index, value in enumerate(weights):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Expected a finite numeric weight at index {index}, got {value!r}."
                )
        return [float(value) for value in weights]
    raise ValueError(
        "Expected weights='sum', 'mean' or one numeric weight per "
        f"component ({count} total), got {weights!r}."
    )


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


def _check_child_bias(branch: dict, path: str) -> None:
    """Reject a child preset that would be replaced during model construction."""
    elements = branch.get("type_map")
    for index, child in enumerate(branch["models"]):
        preset = child.get("preset_out_bias")
        if not preset or "descriptor" not in child or owns_vacuum_reference(child):
            continue
        child_types = child.get("type_map", elements)
        projected = project_preset_out_bias(
            branch.get("preset_out_bias"), elements, child_types
        )
        if canonical_bias(preset, child_types) != projected:
            raise ValueError(
                f"{path}.models[{index}].preset_out_bias differs from the composition. "
                f"Set {path}.preset_out_bias in the parent type order."
            )


def check_branch(
    branch: dict[str, Any],
    path: str,
    *,
    pretrained: bool,
    parent_types: list[str] | None = None,
) -> None:
    from deepmd.dpmodel.definition.bridging import (
        bridge_index,
        concise_bridging_options,
        resolve_bridging_options,
    )

    if is_reserved_task(branch.get("task")) or any(
        map(is_reserved_task, branch.get("model_branch_alias", ()))
    ):
        raise ValueError(
            f"{path} uses 'RANDOM' as a task name or alias reserved for fine-tuning."
        )
    validate_srtab(branch)
    if branch.get("type") == "inner_potential":
        resolve_bridging_options(branch)
    elements = branch.get("type_map", parent_types)
    if branch.get("type") == "linear_ener":
        validate_linear_model(branch)
        if bridge_index(branch) is None and elements:
            _check_child_bias(branch, path)
        resolve_linear_weights(branch.get("weights", "mean"), len(branch["models"]))
    for index, child in enumerate(branch.get("models", ())):
        check_branch(
            child,
            f"{path}.models[{index}]",
            pretrained=pretrained,
            parent_types=elements,
        )
    descriptor = branch.get("descriptor")
    if not isinstance(descriptor, dict):
        return
    validate_component_precisions(branch)
    # Transferred experts retain source slots even when target elements differ.
    expert_types = None if pretrained else elements
    for index, leaf in enumerate(descriptor_leaves(descriptor)):
        validate_descriptor_options(leaf)
        suffix = "" if leaf is descriptor else f".list[{index}]"
        validate_moe_configuration(leaf, expert_types, f"{path}.descriptor{suffix}")
    fitting = branch.get("fitting_net", {})
    defaults = fitting.get("default_fparam")
    if defaults is not None:
        width = fitting.get("numb_fparam", 0)
        default_fparam_array(defaults, width, fitting.get("precision", "default"))
        charge_net = (branch.get("long_range") or {}).get("charge_net") or {}
        if "precision" in charge_net:
            default_fparam_array(defaults, width, charge_net["precision"])
    validate_moe_configuration(fitting, expert_types, f"{path}.fitting_net")
    output = fitting_output_kind(fitting_type_of(branch))
    validate_interaction_output(branch, output)
    if has_bridging(branch):
        concise_bridging_options(branch)
    if output == "density":
        protect_grid_centers(descriptor)
    elif output == "property":
        check_property_name(fitting.get("property_name", "property"))
    # Two independent frame parameters are valid, but can also indicate a
    # dataset with a charge and spin multiplicity stored together in fparam.
    if (
        descriptor.get("type") == "dpa3"
        and descriptor.get("add_chg_spin_ebd")
        and fitting.get("numb_fparam") == 2
    ):
        warnings.warn(
            "DPA3 with `add_chg_spin_ebd=True` and `numb_fparam=2` reads two "
            "independent frame parameters. Supply charge and spin multiplicity "
            "through `charge_spin` or `default_chg_spin` and exclude them "
            "from `fparam`.",
            stacklevel=3,
        )
