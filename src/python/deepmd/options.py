# SPDX-License-Identifier: LGPL-3.0-or-later
"""JSON input, option spellings and task names."""

import json
import logging
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

if TYPE_CHECKING:
    from dargs import (
        Argument,
        Variant,
    )

log = logging.getLogger(__name__)

DEFAULT_TASK_KEY = "Default"
RANDOM_HEAD = "RANDOM"
RANDOM_HEAD_DOC = (
    "RANDOM initializes a conventional head from scratch. For an MoE head, "
    "it keeps shared weights and initializes task-specific parameters."
)


def read_json(filename: str | Path) -> dict[str, Any]:
    """Read a configuration object without resolving its resources or defaults."""
    path = Path(filename)
    if path.suffix != ".json":
        raise ValueError(f"Expected a .json input file, got {str(path)!r}.")
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {str(path)!r}.")
    return data


def normalize_field(field: "Argument", record: dict[str, Any], path: list[str]) -> None:
    """Merge equal spellings before a default can hide which ones were supplied."""
    if not field.alias:
        return
    names = [name for name in (field.name, *field.alias) if name in record]
    if not names:
        return
    first = names[0]
    value = record[first]
    for name in names[1:]:
        other = record[name]
        # Integer literals can denote a real coefficient, but JSON booleans
        # cannot stand in for the numbers zero and one.
        numeric = float in field.dtype and {type(value), type(other)} <= {int, float}
        if other != value or (not numeric and type(other) is not type(value)):
            left = ".".join((*path, first))
            right = ".".join((*path, name))
            raise ValueError(f"Conflicting values for {left} and {right}.")
        del record[name]
    if first != field.name:
        record[field.name] = record.pop(first)


def normalize_choice(
    variant: "Variant", record: dict[str, Any], path: list[str]
) -> None:
    """Use the declared component name when selecting its fields."""
    tag = record.get(variant.flag_name)
    if isinstance(tag, str) and tag in variant.choice_alias:
        record[variant.flag_name] = variant.choice_alias[tag]


def is_reserved_task(name: str | None) -> bool:
    """A fresh fitting must not shadow a task selected by case-insensitive lookup."""
    return isinstance(name, str) and name.casefold() == RANDOM_HEAD.casefold()


def validate_tasks(branches: Any) -> None:
    """Task names become keys in the model state and must be unambiguous."""
    if not isinstance(branches, dict) or not branches:
        raise ValueError("model.model_dict must be a nonempty mapping of tasks.")
    for task, branch in branches.items():
        if not isinstance(task, str) or not task or "." in task:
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


type CheckpointHead = str | Literal[0] | TaskSelection | None


def resolve_task(branches: dict[str, Any], requested: str | None) -> TaskSelection:
    """Resolve an explicit name or alias, or the implicit Default branch."""
    aliases = task_aliases(branches)
    if requested is None and DEFAULT_TASK_KEY not in aliases:
        raise ValueError(f"Select a task from {list(branches)}.")
    name = DEFAULT_TASK_KEY if requested is None else requested
    if name in aliases:
        return TaskSelection(aliases[name], requested)
    folded = name.casefold()
    matches = {task for key, task in aliases.items() if key.casefold() == folded}
    if not matches:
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


def resolve_checkpoint_head(
    branches: dict[str, Any] | None,
    head: CheckpointHead,
    *,
    require_head: bool = False,
    source_task: str | None = None,
) -> str | None:
    """Resolve a task name or alias, returning None for a single-task model.

    A task selected from another definition constrains the identity of a
    multi-task branch. A single-task source can be addressed by its
    recorded task name or by ``Default``, both identifying the same weights.
    An omitted head selects the task named or aliased ``Default``.
    The value 0 explicitly selects the first recorded task in insertion order.
    When ``require_head`` is set, multi-task models require an explicit
    selection even if a Default alias exists.
    """
    expected = None
    if isinstance(head, TaskSelection):
        if branches is None:
            return None
        expected, head = head.name, head.requested
    if require_head and branches is not None and head is None:
        raise ValueError(f"Select a task from {list(branches)}.")
    if head is not None and not isinstance(head, str):
        if type(head) is not int or head != 0:
            raise ValueError(
                f"Expected a task name or 0 for the first task, got {head!r}."
            )
        head = next(iter(branches)) if branches else None
    if branches is None:
        names = [DEFAULT_TASK_KEY]
        if isinstance(source_task, str) and source_task != DEFAULT_TASK_KEY:
            names.append(source_task)
        if head is not None and not any(head.casefold() == n.casefold() for n in names):
            raise ValueError(
                f"Unknown task {head!r}. This single-task checkpoint provides {names}."
            )
        return None
    name = resolve_task(branches, head).name
    if expected is not None and name != expected:
        alias = DEFAULT_TASK_KEY if head is None else head
        raise ValueError(
            f"Task {alias!r} selects {name!r} in the checkpoint and {expected!r} "
            "in the configuration. Select a shared task name."
        )
    if head is None:
        log.info("Using default head %s for multitask model.", name)
    return name
