# SPDX-License-Identifier: LGPL-3.0-or-later
"""Named model presets for the DPA4 family.

A preset names a released model architecture. Writing ``"preset":
"<family>-<grade>-<version>"`` in the ``model`` section of an input file
fills in the architecture-defining regions of the model configuration:
``type``, ``type_map``, ``descriptor``, ``fitting_net`` and optional
model-level options such as ``bridging_method``. Entries written explicitly
next to the preset take precedence: ``type``, ``type_map`` and
``bridging_method`` as a whole, ``descriptor`` and ``fitting_net`` key by key
within a given component type. Changing the type replaces the component,
so a cutoff radius or a fitting width can be overridden, and options that are
not part of an architecture (``use_amp``, ``seed``, ``sel``, charge and spin
conditioning, ...) are supplied alongside the preset, unless a family or
version makes one of them part of its architecture.

Preset tables in :mod:`deepmd.config.preset_data` are organised per
family. Shared descriptor and fitting options are written once, every grade
lists its scaling knobs, and every version defines its descriptor and fitting
options and available grades.

In the multi-task layout a preset next to ``model_dict`` is the base of every
branch and of the ``shared_dict`` entries the branches reference as
``descriptor`` or ``fitting_net``, so a shared descriptor is written as just
its run-specific keys.

Presets are expanded before any other processing of the model configuration
(multi-task sharing, fine-tuning rules, argument checking), see
:func:`expand_model_preset`.
"""

import logging
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
)
from deepmd.config.model import (
    DESCRIPTOR_FIELD_ALIASES,
    DESCRIPTOR_TYPE_ALIASES,
    FITTING_FIELD_ALIASES,
    FITTING_TYPE_ALIASES,
    REPFLOW_FIELD_ALIASES,
)
from deepmd.config.preset_data import (
    MODEL_PRESETS,
    PERIODIC_TABLE,
)

log = logging.getLogger(__name__)

__all__ = [
    "MODEL_PRESETS",
    "PERIODIC_TABLE",
    "expand_model_preset",
    "get_model_preset",
]

# Regions a preset may define. An expanded configuration lists the regions its
# preset defines first, in this order, followed by the remaining explicit
# entries in their original order.
_PRESET_REGIONS = ("type", "type_map", "descriptor", "fitting_net", *BRIDGING_OPTIONS)

# Preset regions whose explicit string value names an entry of ``shared_dict``
# in a multi-task configuration rather than a literal option value.
_SHARED_REF_REGIONS = ("type_map", "descriptor", "fitting_net")

_TYPE_ALIASES = {
    "descriptor": DESCRIPTOR_TYPE_ALIASES,
    "fitting_net": FITTING_TYPE_ALIASES,
}


def get_model_preset(name: str) -> dict[str, Any]:
    """
    Return a copy of the model regions defined by a named preset.

    Parameters
    ----------
    name : str
        The preset name, ``<family>-<grade>-<version>``, matched
        case-insensitively.

    Returns
    -------
    dict[str, Any]
        A deep copy of the preset's ``type`` (when set), ``type_map``,
        ``descriptor``, ``fitting_net`` and optional model-level options
        such as ``bridging_method`` (when set).

    Raises
    ------
    ValueError
        If ``name`` is not a string or names no preset.
    """
    if not isinstance(name, str):
        raise ValueError(f"model preset must be a string naming a preset, got {name!r}")
    key = name.lower()
    if key not in MODEL_PRESETS:
        raise ValueError(
            f"Unknown model preset {name!r}. Available presets: "
            + ", ".join(MODEL_PRESETS)
        )
    return deepcopy(MODEL_PRESETS[key])


def _canonical_fields(
    options: dict[str, Any], aliases: dict[str, str]
) -> dict[str, Any]:
    """Apply aliases before merging explicit fields with preset defaults.

    If both spellings are supplied the duplicate remains visible to strict
    argument checking.
    """
    result = options.copy()
    for field, alias in aliases.items():
        if field not in result and alias in result:
            result[field] = result.pop(alias)
    return result


def _canonicalize_aliases(
    region: str, component_type: Any, explicit: dict[str, Any]
) -> dict[str, Any]:
    """Canonicalize component fields without applying any schema defaults."""
    if not isinstance(component_type, str):
        return explicit
    if region == "fitting_net":
        return _canonical_fields(
            explicit, FITTING_FIELD_ALIASES.get(component_type, {})
        )
    result = _canonical_fields(
        explicit, DESCRIPTOR_FIELD_ALIASES.get(component_type, {})
    )
    if component_type == "dpa3" and isinstance(result.get("repflow"), dict):
        result["repflow"] = _canonical_fields(result["repflow"], REPFLOW_FIELD_ALIASES)
    if component_type == "hybrid" and isinstance(result.get("list"), list):
        result["list"] = [_hybrid_descriptor(item) for item in result["list"]]
    return result


def _hybrid_descriptor(component: Any) -> Any:
    """Resolve the descriptor choice as well as its fields inside a hybrid."""
    if not isinstance(component, dict) or "type" not in component:
        return component
    tag = component["type"]
    for name, aliases in DESCRIPTOR_TYPE_ALIASES.items():
        if tag in aliases:
            tag = name
            break
    return _canonicalize_aliases("descriptor", tag, {**component, "type": tag})


def _merge_region(
    region: str, preset_value: Any, explicit: Any, overrides: list[str]
) -> Any:
    """Combine one preset region with its explicit counterpart.

    Components of the same type are merged key by key: explicit keys
    replace preset keys, other keys supplement the preset, and lists inside
    are replaced as a whole. Switching component type replaces its entire
    configuration. ``type``, ``type_map``, ``bridging_method``, and
    any explicit string reference to ``shared_dict`` for ``type_map``,
    ``descriptor`` or ``fitting_net`` replace the region entirely. Entries
    that change a preset value are appended to ``overrides``; a shared-dict
    reference is wiring, not an override, and is not reported.
    """
    if region in ("descriptor", "fitting_net") and isinstance(explicit, dict):
        base = preset_value.get("type")
        selected = explicit.get("type", base)
        if selected != base:
            aliases = _TYPE_ALIASES[region].get(base, ())
            if selected not in aliases:
                overrides.append(f"{region}.type")
                return _canonicalize_aliases(region, selected, explicit)
            explicit = {**explicit, "type": base}
        explicit = _canonicalize_aliases(region, base, explicit)
        overrides.extend(
            f"{region}.{key}"
            for key, value in explicit.items()
            if key in preset_value and value != preset_value[key]
        )
        return {**preset_value, **explicit}
    if isinstance(explicit, str) and region in _SHARED_REF_REGIONS:
        return explicit
    if explicit != preset_value:
        overrides.append(region)
    return explicit


def _log_expansion(name: str, overrides: list[str], scope: str = "") -> None:
    log.info(
        "Expanded model preset %r%s%s.",
        name,
        scope,
        f" with explicit overrides: {', '.join(overrides)}" if overrides else "",
    )


def _expand_single(model_config: dict[str, Any]) -> dict[str, Any]:
    """Expand the preset of one single-task model or one multi-task branch."""
    if "preset" not in model_config:
        return model_config
    name = model_config["preset"]
    preset = get_model_preset(name)
    expanded: dict[str, Any] = {}
    overrides: list[str] = []
    for region in preset:
        if region not in model_config:
            expanded[region] = preset[region]
        else:
            expanded[region] = _merge_region(
                region, preset[region], model_config[region], overrides
            )
    for key, value in model_config.items():
        if key != "preset" and key not in expanded:
            expanded[key] = value
    _log_expansion(name, overrides)
    return expanded


def _expand_shared_dict(
    name: str, shared_dict: dict[str, Any], branches: dict[str, Any]
) -> dict[str, Any]:
    """Merge the shared entries referenced as ``descriptor`` or ``fitting_net``
    over the corresponding regions of the preset ``name``.
    """
    roles: dict[str, str] = {}
    for branch in branches.values():
        if not isinstance(branch, dict):
            continue
        for region in ("descriptor", "fitting_net"):
            reference = branch.get(region)
            if isinstance(reference, str):
                roles[reference.split(":")[0]] = region
    preset = get_model_preset(name)
    expanded: dict[str, Any] = {}
    overrides: list[str] = []
    merged: list[str] = []
    for key, entry in shared_dict.items():
        if key in roles and isinstance(entry, dict):
            region = roles[key]
            entry = _merge_region(region, preset[region], entry, overrides)
            merged.append(key)
        expanded[key] = entry
    if merged:
        _log_expansion(name, overrides, f" for shared entries {', '.join(merged)}")
    return expanded


def expand_model_preset(model_config: dict[str, Any]) -> dict[str, Any]:
    """
    Expand the ``preset`` entries of a model configuration.

    The single-task ``model`` section and every branch of a multi-task
    ``model_dict`` may carry a ``preset``. In the multi-task layout a
    ``preset`` next to ``model_dict`` is the default for every branch that
    has none of its own and the base of the ``shared_dict`` entries that the
    branches reference as ``descriptor`` or ``fitting_net``; ``type``,
    ``type_map``, ``descriptor``, ``fitting_net`` and ``bridging_method``
    written next to ``model_dict`` are branch defaults in the same way as the
    model-wide options of the PyTorch backend, so they take part in the merge
    of every branch that expands a preset. The preset supplies ``type``,
    ``type_map``, ``descriptor``, ``fitting_net`` and optional model-level
    options such as ``bridging_method``; entries written explicitly take
    precedence within a given component type. Changing the type replaces the
    component. The ``preset`` key itself is removed, so the result is a
    plain model configuration and the function is idempotent. A ``model_dict``
    or a branch that is not a mapping is left to the argument check.

    Parameters
    ----------
    model_config : dict[str, Any]
        The ``model`` section of an input file. It is not modified; the
        explicit values it holds are reused in the result rather than copied.

    Returns
    -------
    dict[str, Any]
        The expanded model configuration, or ``model_config`` itself when it
        carries no preset.

    Raises
    ------
    ValueError
        If a preset name is not a string or is unknown.
    """
    if "model_dict" not in model_config:
        return _expand_single(model_config)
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
    regions = _PRESET_REGIONS
    if has_default:
        regions = tuple(
            dict.fromkeys((*regions, *get_model_preset(model_config["preset"])))
        )
    # Branch defaults: the default preset and the region entries written next
    # to ``model_dict``. Branch entries replace them as whole values.
    defaults = {
        key: model_config[key] for key in ("preset", *regions) if key in model_config
    }
    # Every branch that receives the top-level default, or carries its own
    # preset, is merged with the defaults before its own preset is expanded;
    # a branch that reaches neither path is passed through untouched. The
    # shared-dict role scan below reads these merged branches, so an entry
    # inherited only through a top-level default (a shared-dict reference
    # among them) is still recognised as referenced.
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
        # The regions distributed to every branch above no longer belong at
        # the top level; a downstream backend without its own model-wide
        # cascade would otherwise reject them as unknown top-level keys.
        if key != "preset" and not (has_default and key in regions)
    }
    if has_default and isinstance(model_config.get("shared_dict"), dict):
        expanded["shared_dict"] = _expand_shared_dict(
            model_config["preset"], model_config["shared_dict"], merged_branches
        )
    expanded["model_dict"] = {
        branch_name: (_expand_single(branch) if isinstance(branch, dict) else branch)
        for branch_name, branch in merged_branches.items()
    }
    return expanded
