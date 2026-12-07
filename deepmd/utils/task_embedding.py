# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task-conditioning options shared by the schema and PT-expt fitting."""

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
    if not isinstance(config, Mapping) or set(config) - {"type", "dim", "num_datasets"}:
        raise ValueError("task_embedding accepts only type, dim and num_datasets")
    kind = config.get("type")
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
    resolved = {"type": kind, "dim": dim}
    if kind == "embedding":
        capacity = config.get("num_datasets", 99)
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("task_embedding.num_datasets must be a positive integer")
        resolved["num_datasets"] = capacity
    return resolved


def iter_task_embedding_configs(model: Any) -> Iterator[Mapping[str, Any]]:
    """Visit declared task options, including composed and shared fittings."""
    if isinstance(model, Mapping):
        if "task_embedding" in model:
            yield model
        for value in model.values():
            yield from iter_task_embedding_configs(value)
    elif isinstance(model, list):
        for value in model:
            yield from iter_task_embedding_configs(value)
