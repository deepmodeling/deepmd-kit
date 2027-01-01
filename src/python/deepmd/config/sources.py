# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source group syntax shared by training and analysis."""

from collections.abc import (
    Mapping,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

type DataConfig = Mapping[str, Any] | list[Mapping[str, Any]]


def source_groups(config: DataConfig) -> list[Mapping[str, Any]]:
    """Return the ordered source declarations without applying sampling options."""
    groups = [config] if isinstance(config, Mapping) else config
    if not isinstance(groups, list) or not groups:
        raise ValueError(
            "Data configuration must be a dictionary or a nonempty list of dictionaries."
        )
    if any(not isinstance(group, Mapping) for group in groups):
        raise ValueError("Every data group must be a dictionary.")
    for index, group in enumerate(groups):
        if "systems" not in group:
            raise ValueError(f"Data group {index} is missing required field 'systems'.")
    return groups


def training_sources(script: str | Path, task: str | None) -> list[Mapping[str, Any]]:
    """Read the selected data section without expanding the model or its presets."""
    from deepmd.options import (
        read_json,
    )

    training = read_json(script).get("training", {})
    if "data_dict" in training:
        if task is None or task not in training["data_dict"]:
            raise ValueError(f"Missing training data for task {task!r} in {script}")
        training = training["data_dict"][task]
    if "training_data" not in training:
        raise ValueError(f"Expected training_data for task {task!r} in {script}")
    return source_groups(training["training_data"])
