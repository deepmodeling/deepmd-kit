# SPDX-License-Identifier: LGPL-3.0-or-later
"""JSON input and declared option spellings."""

import json
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from dargs import (
        Argument,
        Variant,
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
