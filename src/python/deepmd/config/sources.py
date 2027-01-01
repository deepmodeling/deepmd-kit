# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source group syntax shared by training and analysis."""

from collections.abc import (
    Mapping,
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
