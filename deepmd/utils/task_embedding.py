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
    dim_case_embd = fitting.get("dim_case_embd", 0)
    if config is None:
        return (
            {"type": "one-hot", "dim_case_embd": dim_case_embd}
            if dim_case_embd
            else None
        )
    if not isinstance(config, Mapping) or set(config) - {"type", "num_datasets"}:
        raise ValueError("task_embedding accepts only type and num_datasets")
    kind = config.get("type")
    if kind not in ("one-hot", "embedding"):
        raise ValueError("task_embedding.type must be one-hot or embedding")
    if type(dim_case_embd) is not int or dim_case_embd <= 0:
        raise ValueError(
            "dim_case_embd must be an explicit positive integer with task_embedding"
        )
    if fitting.get("moe") is not None or (
        kind == "embedding" and fitting.get("case_film_embd", False)
    ):
        raise ValueError(
            "task_embedding cannot be combined with fitting MoE or learned FiLM"
        )
    resolved = {"type": kind, "dim_case_embd": dim_case_embd}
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
