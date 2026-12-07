# SPDX-License-Identifier: LGPL-3.0-or-later
"""Configuration-level traversal and compatibility of learned task vectors."""

from collections.abc import (
    Iterator,
    Mapping,
)
from typing import (
    Any,
)


def resolve_task_embedding(fitting: Mapping[str, Any]) -> dict[str, Any] | None:
    """Resolve the typed interface and the existing one-hot dimension spelling."""
    config = fitting.get("task_embedding")
    legacy_dim = fitting.get("dim_case_embd", 0)
    if config is None:
        return {"type": "one-hot", "dim": legacy_dim} if legacy_dim else None
    if not isinstance(config, Mapping) or set(config) - {"type", "dim"}:
        raise ValueError("task_embedding accepts only type and dim")
    # Earlier experimental checkpoint metadata had a dimension without a tag.
    # User input goes through the schema, where the type tag is required.
    kind = config.get("type", "embedding")
    if kind not in ("one-hot", "embedding"):
        raise ValueError("task_embedding.type must be one-hot or embedding")
    dim = config.get("dim")
    if type(dim) is not int or dim <= 0:
        raise ValueError("task_embedding.dim must be an explicit positive integer")
    if legacy_dim:
        raise ValueError("task_embedding cannot be combined with dim_case_embd")
    if fitting.get("moe") is not None or (
        kind == "embedding" and fitting.get("case_film_embd", False)
    ):
        raise ValueError(
            "task_embedding cannot be combined with fitting MoE or learned FiLM"
        )
    return {"type": kind, "dim": dim}


def iter_task_embedding_configs(
    model: Any, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Mapping[str, Any]]]:
    """Walk task options in models, compositions and shared definitions."""
    if isinstance(model, Mapping):
        if "task_embedding" in model:
            yield path, model
        for key, value in model.items():
            yield from iter_task_embedding_configs(value, (*path, key))
    elif isinstance(model, list):
        for index, value in enumerate(model):
            yield from iter_task_embedding_configs(value, (*path, str(index)))


def validate_task_embedding_loading(
    target: Mapping[str, Any],
    source: Mapping[str, Any],
    *,
    adopt_source_config: bool = False,
) -> None:
    """Keep the pretrained representation, optionally inheriting an omitted one."""
    target_fittings = dict(iter_task_embedding_configs(target))
    source_fittings = dict(iter_task_embedding_configs(source))
    for path in sorted(target_fittings.keys() | source_fittings.keys()):
        target_fitting = target_fittings.get(path, {})
        target_task = resolve_task_embedding(target_fitting)
        source_task = resolve_task_embedding(source_fittings.get(path, {}))
        if not any(
            config and config["type"] == "embedding"
            for config in (target_task, source_task)
        ):
            continue
        if adopt_source_config and target_fitting.get("task_embedding") is None:
            continue
        if target_task != source_task:
            raise ValueError(
                f"task_embedding must match pretrained mode and dim at {'.'.join(path)}; "
                "legacy one-hot checkpoints are not converted"
            )
