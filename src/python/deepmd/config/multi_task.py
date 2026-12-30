# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared parameters and task-specific settings for multi-task models."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from typing import (
    Any,
)

# References to a component in ``shared_dict`` bind its parameters across
# branches. References to settings provide a copy for each branch.
SHARED_COMPONENTS = ("descriptor", "fitting_net", "long_range")
SHARED_SETTINGS = ("type_map", "spin", "preset_out_bias")
SHARED_ENTRIES = (*SHARED_SETTINGS, *SHARED_COMPONENTS)


def split_shared_reference(reference: str) -> tuple[str, str | None]:
    """Split a shared name and its optional level before resolving the component."""
    name, separator, level = reference.partition(":")
    return name, level if separator else None


def parse_shared_type(name: str) -> tuple[str, int | None]:
    """Resolve the component and optional hybrid index of a sharing link."""
    if name in SHARED_COMPONENTS:
        return name, None
    kind, _, index = name.partition("_hybrid_")
    if kind == "descriptor" and index.isdecimal():
        return kind, int(index)
    raise ValueError(f"Unknown shared component {name!r}.")


def cascade_top_level_defaults(model_config: dict[str, Any]) -> None:
    """Give each branch its own settings before resolving shared references."""
    defaults = {
        key: model_config.pop(key)
        for key in tuple(model_config)
        if key not in ("model_dict", "shared_dict")
    }
    # YAML aliases can point several tasks at one mapping. Resolving one
    # task's references must leave the other tasks' names available.
    branches = model_config["model_dict"]
    for task, branch in branches.items():
        branches[task] = deepcopy(defaults | branch)


def preprocess_shared_params(
    model_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Expand ``shared_dict`` references and generate runtime sharing links.

    Parameters
    ----------
    model_config : dict[str, Any]
        Multi-task model configuration containing ``model_dict`` and an optional
        ``shared_dict``. String references to shared components and settings
        are replaced in-place by their configurations. Top-level defaults
        apply to every branch without an explicit value.

    Returns
    -------
    model_config : dict[str, Any]
        The input configuration with shared references expanded.
    shared_links : dict[str, Any]
        Each referenced component of ``shared_dict`` maps to its ordered
        task links. Its implementation is selected when building the model.

    Raises
    ------
    ValueError
        If a reference is missing, a sharing level is invalid or tasks do
        not define the same type map in the same order.
    """
    cascade_top_level_defaults(model_config)
    branches = model_config["model_dict"]
    shared_dict = model_config.get("shared_dict", {})
    shared_links: dict[str, Any] = {}

    def resolve(reference: str, task: str, field: str, suffix: str = "") -> Any:
        name, level = split_shared_reference(reference)
        if name not in shared_dict:
            raise ValueError(
                f"Task {task!r} references {field} {name!r} missing from shared_dict."
            )
        if field in SHARED_COMPONENTS:
            try:
                sharing_level = 0 if level is None else int(level)
            except ValueError as error:
                raise ValueError(
                    f"Task {task!r} has an invalid sharing level in "
                    f"{field}={reference!r}. Use name or name:integer."
                ) from error
            group = shared_links.setdefault(name, {"links": []})
            group["links"].append(
                {
                    "model_key": task,
                    "shared_type": field + suffix,
                    "shared_level": sharing_level,
                }
            )
        return deepcopy(shared_dict[name])

    for task, branch in branches.items():
        for field, value in branch.items():
            if field not in SHARED_ENTRIES:
                continue
            if isinstance(value, str):
                branch[field] = resolve(value, task, field)
            elif isinstance(value, dict) and value.get("type") == "hybrid":
                value["list"] = [
                    resolve(item, task, field, f"_hybrid_{index}")
                    if isinstance(item, str)
                    else item
                    for index, item in enumerate(value["list"])
                ]

    # Spin models provide more general type embeddings and precede other
    # branches when selecting the base for parameter sharing.
    for group in shared_links.values():
        group["links"].sort(
            key=lambda link: (
                "spin" not in branches[link["model_key"]],
                link["shared_level"],
            )
        )
    type_maps = [params.get("type_map") for params in branches.values()]
    if (
        not type_maps
        or type_maps[0] is None
        or any(type_map != type_maps[0] for type_map in type_maps[1:])
    ):
        raise ValueError(
            "Multitask models must define the same type_map, including element order."
        )
    return model_config, shared_links
