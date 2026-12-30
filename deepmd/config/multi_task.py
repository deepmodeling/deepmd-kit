# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared parameters and task-specific settings for multi-task models."""

from collections.abc import (
    Collection,
    Iterator,
    Mapping,
    Sequence,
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


def cascade_top_level_defaults(model_config: dict[str, Any]) -> None:
    """Lower model-wide entries into each multi-task branch in-place."""
    reserved_top_level = ("model_dict", "shared_dict")
    top_level_defaults = {
        k: deepcopy(v) for k, v in model_config.items() if k not in reserved_top_level
    }
    for branch in model_config["model_dict"].values():
        for k, v in top_level_defaults.items():
            branch.setdefault(k, deepcopy(v))
    for k in top_level_defaults:
        model_config.pop(k, None)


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
        If branches do not all define the same type map in the same order.
    """
    cascade_top_level_defaults(model_config)
    branches = model_config["model_dict"]
    shared_dict = model_config.get("shared_dict", {})
    shared_links: dict[str, Any] = {}

    def resolve(reference: str, task: str, field: str, suffix: str = "") -> Any:
        name, separator, level = reference.partition(":")
        if name not in shared_dict:
            raise ValueError(
                f"Task {task!r} references {field} {name!r} missing from shared_dict."
            )
        if field in SHARED_COMPONENTS:
            group = shared_links.setdefault(name, {"links": []})
            group["links"].append(
                {
                    "model_key": task,
                    "shared_type": field + suffix,
                    "shared_level": int(level) if separator else 0,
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


def case_indices(
    keys: list[str],
    dimension: int,
    *,
    inherited: Sequence[Sequence[float]] = (),
) -> dict[str, int]:
    """Assign unused one-hot codes to tasks in alphabetical order.

    A fine-tuning group assigns different codes to its new tasks and
    prefers columns that no inherited task uses. Existing codes remain
    valid even when several branches select the same checkpoint head.
    """
    if dimension == 0:
        return {}
    occupied = {
        code.index(1.0)
        for code in inherited
        if code.count(0.0) == dimension - 1 and 1.0 in code
    }
    if len(keys) > dimension:
        raise ValueError(
            f"dim_case_embd={dimension} is too small for "
            f"{len(keys)} tasks requiring distinct case indices."
        )
    columns = sorted(range(dimension), key=occupied.__contains__)
    return dict(zip(sorted(keys), columns, strict=False))


def shared_finetune_groups(
    rules: Mapping[str, Any],
    groups: Mapping[str, Any] | None,
    *,
    fresh_long_range: Collection[str] = (),
) -> Iterator[tuple[str, list[str], list[str]]]:
    """Partition shared readouts by the source of their parameters.

    A task can add a long-range module to an inherited local fitting.
    Only the weight transfer identifies which long-range modules are new.
    """
    for name, group in (groups or {}).items():
        links = group["links"]
        if len(links) < 2:
            continue
        component = links[0]["shared_type"]
        if component not in ("fitting_net", "long_range") or any(
            link["shared_type"] != component or link["shared_level"] != 0
            for link in links
        ):
            continue
        inherited, fresh = [], []
        for link in links:
            key = link["model_key"]
            is_new = (
                key in fresh_long_range
                if component == "long_range"
                else rules[key].get_random_fitting()
            )
            if is_new:
                fresh.append(key)
            else:
                inherited.append(key)
        if fresh:
            yield name, inherited, fresh


def get_case_embd_config(
    model_params: dict[str, Any],
    *,
    finetune_links: Mapping[str, Any] | None = None,
    shared_links: Mapping[str, Any] | None = None,
) -> tuple[bool, dict[str, int]]:
    """Select initial one-hot case codes for a multi-task model.

    A fresh model uses alphabetically ordered task names. Fine-tuning preserves
    this initialization when it fits, but inherited codes come from the source
    weights and need no new slots. Only new tasks sharing one fitting require
    distinct initial codes when the target has more names than case columns.
    """
    branches = model_params["model_dict"]
    dimensions = [
        branch.get("fitting_net", {}).get("dim_case_embd", 0)
        for branch in branches.values()
    ]
    if len(set(dimensions)) != 1:
        raise ValueError(
            "All models must have the same dimension of case embedding, "
            f"while the settings are: {dimensions}"
        )
    dimension = dimensions[0]
    if finetune_links is None or dimension >= len(branches):
        indices = case_indices(list(branches), dimension)
    else:
        indices = {}
        for _, _, keys in shared_finetune_groups(finetune_links, shared_links):
            if len(keys) > 1:
                indices.update(case_indices(keys, dimension))
    return bool(indices), indices
