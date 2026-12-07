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
    return {"type": kind, "dim": dim}


def iter_fitting_configs(
    model: Mapping[str, Any],
) -> Iterator[tuple[tuple[str, ...], Mapping[str, Any]]]:
    """Visit fittings and shared references in single, multi and composed models."""

    def walk(
        node: Mapping[str, Any],
        path: tuple[str, ...],
        shared: Mapping[str, Any],
    ) -> Iterator[tuple[tuple[str, ...], Mapping[str, Any]]]:
        shared = {**shared, **node.get("shared_dict", {})}
        fitting = node.get("fitting_net")
        if isinstance(fitting, str):
            fitting = shared.get(fitting.split(":", 1)[0])
        if isinstance(fitting, Mapping):
            yield (*path, "fitting_net"), fitting
        for index, child in enumerate(node.get("models", ())):
            if isinstance(child, Mapping):
                yield from walk(child, (*path, "models", str(index)), shared)

    branches = model.get("model_dict", {"Default": model})
    for key, branch in branches.items():
        yield from walk(branch, (key,), model.get("shared_dict", {}))


def validate_task_embedding_loading(
    target: Mapping[str, Any],
    source: Mapping[str, Any],
    *,
    adopt_source_config: bool = False,
) -> None:
    """Reject implicit conditioning conversion, even when tensor shapes match.

    Fine-tuning with the pretrained script may inherit an omitted mode from
    that script. Normal initialization and restart must keep the same mode.
    """
    target_fittings = dict(iter_fitting_configs(target))
    source_fittings = dict(iter_fitting_configs(source))
    for path in sorted(target_fittings.keys() | source_fittings.keys()):
        target_fitting = target_fittings.get(path, {})
        target_task = resolve_task_embedding(target_fitting)
        source_task = resolve_task_embedding(source_fittings.get(path, {}))
        target_task = (
            target_task if target_task and target_task["type"] == "embedding" else None
        )
        source_task = (
            source_task if source_task and source_task["type"] == "embedding" else None
        )
        if target_task is None and source_task is None:
            continue
        if (
            source_task is not None
            and target_task is None
            and adopt_source_config
            and target_fitting.get("task_embedding") is None
        ):
            continue
        location = ".".join(path)
        if target_task is None or source_task is None:
            raise ValueError(
                f"Checkpoint task_embedding mode mismatch at {location!r}: "
                "legacy one-hot checkpoints are not converted, and loading "
                "must retain the pretrained task_embedding mode."
            )
        if target_task["dim"] != source_task["dim"]:
            raise ValueError(
                f"task_embedding.dim at {location!r} must match the pretrained fitting"
            )
