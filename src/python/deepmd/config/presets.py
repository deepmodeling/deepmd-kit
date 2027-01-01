# SPDX-License-Identifier: LGPL-3.0-or-later
"""Expand installed model presets and restore recorded task definitions."""

import logging
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

from deepmd.components import (
    DESCRIPTOR_TYPE_ALIASES,
    FITTING_TYPE_ALIASES,
)
from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
)
from deepmd.config.multi_task import (
    SHARED_ENTRIES,
    SharedGroup,
    preprocess_shared_params,
    shared_references,
)
from deepmd.config.preset_data import (
    MODEL_PRESETS,
)
from deepmd.dpmodel.options.common import (
    canonical_fields,
)
from deepmd.dpmodel.options.descriptor.fields import (
    DESCRIPTOR_FIELD_ALIASES,
    REPFLOW_FIELD_ALIASES,
)
from deepmd.dpmodel.options.fitting import (
    FITTING_FIELD_ALIASES,
)

log = logging.getLogger(__name__)

__all__ = [
    "MODEL_PRESETS",
    "expand_model_preset",
    "get_model_preset",
    "resolve_model_input",
]

_PRESET_REGIONS = ("type", "type_map", "descriptor", "fitting_net", *BRIDGING_OPTIONS)

_TYPE_ALIASES = {
    "descriptor": DESCRIPTOR_TYPE_ALIASES,
    "fitting_net": FITTING_TYPE_ALIASES,
}


def get_model_preset(name: str) -> dict[str, Any]:
    """Return an independent deep copy of the named preset, ignoring case."""
    return deepcopy(_preset(name, MODEL_PRESETS))


def _preset(name: str, catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Read the catalog entry. Each model owns a copy of its defaults."""
    if not isinstance(name, str):
        raise ValueError(f"model preset must be a string naming a preset, got {name!r}")
    key = name.lower()
    if key not in catalog:
        raise ValueError(
            f"Unknown model preset {name!r}. Available presets: " + ", ".join(catalog)
        )
    return catalog[key]


def _canonicalize_aliases(
    region: str, explicit: dict[str, Any], default_type: str | None = None
) -> dict[str, Any]:
    """Canonicalize component fields without applying any schema defaults."""
    component_type = explicit.get("type", default_type)
    if not isinstance(component_type, str):
        return explicit
    for name, aliases in _TYPE_ALIASES[region].items():
        if component_type in aliases:
            component_type = name
            explicit = {**explicit, "type": name}
            break
    if region == "fitting_net":
        return canonical_fields(explicit, FITTING_FIELD_ALIASES.get(component_type, {}))
    result = canonical_fields(
        explicit, DESCRIPTOR_FIELD_ALIASES.get(component_type, {})
    )
    if component_type == "dpa3" and isinstance(result.get("repflow"), dict):
        result["repflow"] = canonical_fields(result["repflow"], REPFLOW_FIELD_ALIASES)
    if component_type == "hybrid" and isinstance(result.get("list"), list):
        result["list"] = [
            _canonicalize_aliases("descriptor", item)
            if isinstance(item, dict)
            else item
            for item in result["list"]
        ]
    return result


def _merge_region(
    region: str, preset_value: Any, explicit: Any, overrides: list[str]
) -> Any:
    """Replace lists as a whole and omit shared references from override logs."""
    if (
        region in _TYPE_ALIASES
        and isinstance(explicit, dict)
        and isinstance(preset_value, dict)
    ):
        preset_value = _canonicalize_aliases(region, preset_value)
        base = preset_value.get("type")
        explicit = _canonicalize_aliases(region, explicit, base)
        if explicit.get("type", base) != base:
            overrides.append(f"{region}.type")
            return explicit
        overrides.extend(
            f"{region}.{key}"
            for key, value in explicit.items()
            if key in preset_value and value != preset_value[key]
        )
        return {**preset_value, **explicit}
    if isinstance(explicit, str) and region in SHARED_ENTRIES:
        return explicit
    if explicit != preset_value:
        overrides.append(region)
    return explicit


def _log_expansion(
    name: str, overrides: list[str], scope: str, *, recorded: bool
) -> None:
    source = "the checkpoint definition of preset" if recorded else "preset"
    log.info(
        "%s uses %s %r%s.",
        scope,
        source,
        name,
        f" with overrides {', '.join(overrides)}" if overrides else "",
    )


def _expand_single(
    model_config: dict[str, Any],
    base: dict[str, Any],
    *,
    recorded: bool,
    task: str | None = None,
) -> dict[str, Any]:
    """Apply one task's explicit values to its independent model definition."""
    expanded = deepcopy(base)
    expanded.pop("preset", None)
    overrides: list[str] = []
    for key, value in model_config.items():
        if key == "preset":
            continue
        if key in expanded:
            value = _merge_region(key, expanded[key], value, overrides)
        expanded[key] = value
    if overrides or task is None:
        scope = "Model" if task is None else f"Task {task!r}"
        _log_expansion(model_config["preset"], overrides, scope, recorded=recorded)
    return expanded


def _expand_shared_dict(
    name: str,
    shared_dict: dict[str, Any],
    branches: dict[str, Any],
    default: dict[str, Any],
    recorded: dict[str, Any] | None,
) -> dict[str, Any]:
    """Restore shared declarations separately from normalized task settings."""
    saved = recorded.get("shared_dict", {}) if recorded else {}
    tasks = recorded.get("model_dict", {}) if recorded else {}
    expanded = shared_dict.copy()
    for key, references in shared_references(branches).items():
        region = references[0].field
        entry = shared_dict.get(key)
        if region not in _TYPE_ALIASES or not isinstance(entry, dict):
            continue
        # Only a model-wide preset supplies defaults for a shared declaration.
        # A checkpoint without the declaration has an effective definition in
        # each task. Explicit fields must resolve any disagreement between them.
        bases = (
            [ref.recorded_value(tasks) for ref in references]
            if recorded and key not in saved
            else [saved.get(key, default.get(region))]
        )
        for index, base in enumerate(bases):
            overrides: list[str] = []
            value = (
                _merge_region(region, deepcopy(base), entry, overrides)
                if isinstance(base, dict)
                else entry
            )
            if index and value != expanded[key]:
                raise ValueError(
                    f"Tasks {references[0].task!r} and {references[index].task!r} "
                    f"record different defaults for {region} {key!r}. "
                    "Specify the conflicting fields in shared_dict."
                )
            expanded[key] = value
            if not index and overrides:
                _log_expansion(
                    name, overrides, f"Shared entry {key!r}", recorded=bool(recorded)
                )
    return expanded


def resolve_model_input(
    model: dict[str, Any], *, recorded: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, SharedGroup] | None]:
    """Resolve architecture defaults and parameter ownership before inheritance."""
    model = expand_model_preset(model, recorded=recorded)
    if "model_dict" in model:
        return preprocess_shared_params(model)
    return model, None


def expand_model_preset(
    model_config: dict[str, Any],
    *,
    recorded: dict[str, Any] | None = None,
    catalog: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Expand presets before resolving shared references and training inputs.

    A preset supplies the model type, type map, descriptor, fitting network
    and any architecture-specific options. Explicit values replace defaults.
    For a descriptor or fitting of the same type, only the supplied fields
    are replaced, including whole lists. Changing type replaces the component.

    In multi-task inputs, a preset next to ``model_dict`` supplies the base
    for branches without their own preset and for shared descriptor and
    fitting declarations. A branch value replaces the corresponding
    model-wide override before expansion.

    Parameters
    ----------
    model_config
        The model section. Explicit values may be reused in the result.
    recorded
        On restart, tasks requesting a preset use recorded definitions as
        the base for their overrides instead of the installed catalog.
    catalog
        Version-specific defaults for an archived input. New inputs use
        the installed catalog.

    Returns
    -------
    dict[str, Any]
        A model definition without preset keys, or the original object if
        no preset applies. The input is unchanged.

    Raises
    ------
    ValueError
        If a catalog lookup requires an invalid name or a task has no
        corresponding recorded definition.
    """
    if catalog is None:
        catalog = MODEL_PRESETS
    if "model_dict" not in model_config:
        if "preset" not in model_config:
            return model_config
        return _expand_single(
            model_config,
            recorded or _preset(model_config["preset"], catalog),
            recorded=bool(recorded),
        )
    branches = model_config["model_dict"]
    has_default = "preset" in model_config
    if not isinstance(branches, dict) or (
        not has_default
        and not any(
            isinstance(branch, dict) and "preset" in branch
            for branch in branches.values()
        )
    ):
        return model_config
    saved_tasks = recorded.get("model_dict", {}) if recorded else {}
    default = (
        _preset(model_config["preset"], catalog) if has_default and not recorded else {}
    )
    regions = set(_PRESET_REGIONS).union(default)
    if recorded:
        # Recorded tasks already contain the defaults cascaded from the top
        # level. Apply explicit model-wide overrides before restoring them.
        regions.update(model_config.keys() - {"preset", "model_dict", "shared_dict"})
    # Branch defaults: the default preset and the region entries written next
    # to ``model_dict``. Branch entries replace them as whole values.
    defaults = {
        key: value
        for key, value in model_config.items()
        if key == "preset" or key in regions
    }
    # A branch can inherit a shared reference from the top level. Resolve
    # these references before choosing defaults for the shared components.
    merged_branches = {
        branch_name: (
            {**defaults, **branch}
            if isinstance(branch, dict) and (has_default or "preset" in branch)
            else branch
        )
        for branch_name, branch in branches.items()
    }
    expanded = {
        key: value
        for key, value in model_config.items()
        # The branches already own these regions after preset expansion.
        if key != "preset" and not (has_default and key in regions)
    }
    if has_default and isinstance(model_config.get("shared_dict"), dict):
        expanded["shared_dict"] = _expand_shared_dict(
            model_config["preset"],
            model_config["shared_dict"],
            merged_branches,
            default,
            recorded,
        )
    presets: dict[str, list[str]] = {}
    for task, branch in merged_branches.items():
        if not isinstance(branch, dict) or "preset" not in branch:
            continue
        if recorded:
            if task not in saved_tasks:
                raise ValueError(f"No recorded model definition for task {task!r}.")
            base = saved_tasks[task]
        elif has_default and branch["preset"] == model_config["preset"]:
            base = default
        else:
            base = _preset(branch["preset"], catalog)
        presets.setdefault(branch["preset"], []).append(task)
        merged_branches[task] = _expand_single(
            branch, base, task=task, recorded=bool(recorded)
        )
    for name, tasks in presets.items():
        source = "checkpoint" if recorded else "catalog"
        log.info("Expanded %s preset %r for tasks %s.", source, name, tasks)
    expanded["model_dict"] = merged_branches
    return expanded
