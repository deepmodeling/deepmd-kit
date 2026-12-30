# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
    TypeAlias,
)

log = logging.getLogger(__name__)


def get_model_dict(
    model_dict: dict[str, Any],
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Map task names and aliases to canonical names and inspection metadata."""
    aliases = {name: name for name in model_dict}
    details = {}
    for name, branch in model_dict.items():
        names = branch.get("model_branch_alias", [])
        details[name] = {"alias": names, "info": branch.get("info", {})}
        for alias in names:
            if alias in aliases:
                raise ValueError(
                    f"Alias {alias!r} for task {name!r} already belongs to "
                    f"task {aliases[alias]!r}."
                )
            aliases[alias] = name
    return aliases, details


@dataclass(frozen=True)
class TaskSelection:
    """Canonical task identity and the name or alias used to select it."""

    name: str
    requested: str | None


CheckpointHead: TypeAlias = str | int | TaskSelection | None


def resolve_task(branches: dict[str, Any], requested: str | None) -> TaskSelection:
    """Resolve an explicit name or alias, or the implicit Default branch."""
    aliases, _ = get_model_dict(branches)
    if requested is None and "Default" not in aliases:
        raise ValueError(
            f"Multi-task model has tasks {list(branches)}. "
            "Please pass --task to select one."
        )
    name = "Default" if requested is None else requested
    if name in aliases:
        return TaskSelection(aliases[name], requested)
    folded = name.casefold()
    matches = {task for key, task in aliases.items() if key.casefold() == folded}
    if not matches:
        raise ValueError(
            f"Task '{name}' not found. Pass --task with one of {list(branches)} "
            f"or an alias. Aliases: {list(aliases)}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Task {name!r} is ambiguous across {sorted(matches)}. "
            "Use the exact spelling of a task name or alias."
        )
    (task,) = matches
    return TaskSelection(task, requested)


def resolve_checkpoint_head(
    branches: dict[str, Any] | None,
    head: CheckpointHead,
    *,
    require_head: bool = False,
) -> str | None:
    """Resolve a task name or alias, returning None for a single-task model.

    A task selected from another definition constrains the identity of a
    multi-task branch. A single-task model has no branch to select.
    Inspection uses the integer zero to load the first branch even when
    the checkpoint has no Default. Task selection by index is unsupported.
    When ``require_head`` is set, multi-task models require an explicit
    selection even if a Default alias exists.
    """
    expected = None
    if isinstance(head, TaskSelection):
        if branches is None:
            return None
        expected, head = head.name, head.requested
    if require_head and branches is not None and head is None:
        raise ValueError(
            "Multi-task model requires --task to select a branch. "
            f"Available tasks: {list(branches)}"
        )
    if head is not None and not isinstance(head, str):
        if type(head) is not int or head != 0:
            raise ValueError(f"Expected a task name or 0 for inspection, got {head!r}.")
        head = next(iter(branches)) if branches else None
    if branches is None:
        if head is not None and head.lower() != "default":
            raise ValueError(
                f"Task '{head}' not found. A single-task checkpoint only provides 'Default'."
            )
        return None
    name = resolve_task(branches, head).name
    if expected is not None and name != expected:
        alias = "Default" if head is None else head
        raise ValueError(
            f"Task {alias!r} selects {name!r} in the checkpoint and {expected!r} "
            "in the configuration. Pass --task with a shared branch name."
        )
    if head is None:
        log.info("Using default head %s for multitask model.", name)
    return name


def select_model_branch(
    data: dict[str, Any], head: str | None = None
) -> dict[str, Any]:
    """Select a single deployment record without mutating a portable checkpoint.

    Multi-task exports require an explicit task. Optimizer and averaging
    state refer to the original set of tasks and their shared parameters.
    """
    script = data["model_def_script"]
    branches = script.get("model_dict")
    name = resolve_checkpoint_head(branches, head, require_head=True)
    selected = {key: value for key, value in data.items() if key != "training"}
    if name is not None:
        selected["model"] = data["model"]["model_dict"][name]
        params = dict(branches[name])
        if "current_step" in script:
            params["current_step"] = script["current_step"]
        selected["model_def_script"] = params
        minimum = data.get("min_nbor_dist")
        if isinstance(minimum, dict):
            selected["min_nbor_dist"] = minimum.get(name)
    return selected
