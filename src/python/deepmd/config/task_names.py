# SPDX-License-Identifier: LGPL-3.0-or-later
"""Canonical task names and request spellings."""

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

DEFAULT_TASK_KEY = "Default"
RANDOM_HEAD = "RANDOM"
RANDOM_HEAD_DOC = (
    "RANDOM initializes a conventional head from scratch. For an MoE head, "
    "it keeps shared weights and initializes task-specific parameters."
)


def is_reserved_task(name: str | None) -> bool:
    """A fresh fitting must not shadow a task selected by case-insensitive lookup."""
    return isinstance(name, str) and name.casefold() == RANDOM_HEAD.casefold()


def validate_tasks(branches: Any) -> None:
    """Task names become keys in the model state and must be unambiguous."""
    if not isinstance(branches, dict) or not branches:
        raise ValueError("model.model_dict must be a nonempty mapping of tasks.")
    for task, branch in branches.items():
        if not isinstance(task, str) or not task.strip() or "." in task:
            raise ValueError(
                f"model.model_dict requires nonempty task names without dots, got {task!r}."
            )
        if is_reserved_task(task):
            raise ValueError("The task name 'RANDOM' is reserved for fine-tuning.")
        if not isinstance(branch, dict):
            raise ValueError(f"model.model_dict.{task} must be a mapping.")


def task_aliases(model_dict: dict[str, Any]) -> dict[str, str]:
    """Map each distinct task name or alias to its canonical task name."""
    aliases = {name: name for name in model_dict}
    for name, branch in model_dict.items():
        for alias in branch.get("model_branch_alias", []):
            if alias in aliases:
                raise ValueError(
                    f"Alias {alias!r} for task {name!r} already belongs to "
                    f"task {aliases[alias]!r}."
                )
            aliases[alias] = name
    return aliases


@dataclass(frozen=True)
class TaskSelection:
    """Canonical task identity and the name or alias used to select it."""

    name: str
    requested: str | None

    @classmethod
    def fixed(cls, name: str | None) -> "TaskSelection | None":
        """Match an already selected task by its recorded name alone."""
        return None if name is None else cls(name, name)


def resolve_task(branches: dict[str, Any], requested: str | None) -> TaskSelection:
    """Resolve an explicit name or alias, or the implicit Default branch."""
    aliases = task_aliases(branches)
    name = DEFAULT_TASK_KEY if requested is None else requested
    if name in aliases:
        return TaskSelection(aliases[name], requested)
    folded = name.casefold()
    matches = {task for key, task in aliases.items() if key.casefold() == folded}
    if not matches:
        if requested is None:
            raise ValueError(f"Select a task from {list(branches)}.")
        raise ValueError(
            f"Unknown task {name!r}. Available task names and aliases are {list(aliases)}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Task {name!r} is ambiguous across {sorted(matches)}. "
            "Use the exact spelling of a task name or alias."
        )
    (task,) = matches
    return TaskSelection(task, requested)
