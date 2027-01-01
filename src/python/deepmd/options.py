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


def _equal_values(left: Any, right: Any) -> bool:
    """Compare typed JSON values without treating booleans as numbers."""
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _equal_values(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _equal_values(value, right[key]) for key, value in left.items()
        )
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def normalize_field(field: "Argument", record: dict[str, Any], path: list[str]) -> None:
    """Merge equal spellings before a default can hide which ones were supplied."""
    if not field.alias:
        return
    names = [name for name in (field.name, *field.alias) if name in record]
    if not names:
        return
    if len(names) > 1:
        from dargs.dargs import (
            ArgumentError,
        )

        # Python equality alone cannot distinguish [True] or [1.0] from
        # [1]. Validate each spelling before discarding a duplicate.
        for name in names:
            try:
                field.check({field.name: record[name]})
            except ArgumentError as error:
                location = ".".join((*path, name))
                raise ValueError(f"Invalid value for {location}: {error}") from error
    first = names[0]
    value = record[first]
    for name in names[1:]:
        if not _equal_values(value, record[name]):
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


type CheckpointHead = str | Literal[0] | None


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


def resolve_checkpoint_head(
    branches: dict[str, Any] | None,
    head: CheckpointHead,
    *,
    require_head: bool = False,
    source_task: str | None = None,
) -> str | None:
    """Resolve a task name or alias, returning None for a single-task model.

    A single-task source can be addressed by its
    recorded task name or by ``Default``, both identifying the same weights.
    An omitted head selects the task named or aliased ``Default``.
    The value 0 explicitly selects the first recorded task in insertion order.
    When ``require_head`` is set, multi-task models require an explicit
    selection even if a Default alias exists.
    """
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
    if head is None:
        log.info("Using default head %s for multitask model.", name)
    return name
