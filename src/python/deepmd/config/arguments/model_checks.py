# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cross-component checks and conditional defaults for model input."""

import warnings
from typing import (
    Any,
)

from deepmd.components import (
    DPA4_TYPES,
)
from deepmd.config.bridging import (
    bridge_index,
    concise_bridging_options,
    resolve_bridging_options,
)
from deepmd.config.model import (
    descriptor_leaves,
    fitting_output_kind,
    fitting_type_of,
    has_bridging,
    owns_vacuum_reference,
    protect_grid_centers,
    validate_component_precisions,
    validate_interaction_output,
    validate_linear_model,
    validate_model_input,
    validate_srtab,
)
from deepmd.dpmodel.elements.output_bias import (
    canonical_bias,
    project_preset_out_bias,
)
from deepmd.dpmodel.options.composition import (
    resolve_linear_weights,
)
from deepmd.dpmodel.options.dpa4 import (
    validate_dpa4_options,
)
from deepmd.dpmodel.options.fitting import (
    check_property_name,
    default_fparam_array,
)
from deepmd.dpmodel.registry import (
    installed_component,
)
from deepmd.options import (
    is_reserved_task,
)

from .experts import (
    validate_moe_configuration,
)


def check_model_config(data: dict[str, Any], *, pretrained: bool) -> None:
    """Check each task independently, including the children of a composition."""
    model = data.get("model", {})
    for task, branch in model.get("model_dict", {"": model}).items():
        validate_model_input(branch)
        path = f"model.model_dict.{task}" if task else "model"
        _check_branch(branch, path, pretrained=pretrained)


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


def _check_branch(
    branch: dict[str, Any],
    path: str,
    *,
    pretrained: bool,
    parent_types: list[str] | None = None,
) -> None:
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
        _check_branch(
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
        kind = leaf.get("type")
        if kind in DPA4_TYPES:
            validate_dpa4_options(leaf)
        elif kind:
            extension = installed_component("descriptor", kind)
            if extension is not None:
                extension.constructor.validate_config(leaf)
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
