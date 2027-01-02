# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source group syntax shared by training and analysis."""

from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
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
    from deepmd.config.input import (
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


type BatchSize = int | str | list[int]


def is_batch_count(size: object) -> bool:
    """Check a positive frame count or atom budget, excluding booleans."""
    return isinstance(size, int) and not isinstance(size, bool) and size > 0


@dataclass(frozen=True)
class BatchRule:
    """A frame count or atom budget shared by all dataset readers."""

    mode: str
    size: int

    @classmethod
    def parse(cls, spec: int | str) -> "BatchRule":
        """Resolve one positive batch setting before opening the source."""
        if spec == "auto":
            return cls("auto", 32)
        if isinstance(spec, str):
            mode, _, value = spec.partition(":")
            if mode not in {"auto", "max", "filter", "mixed", "mix"}:
                raise ValueError(f"Unknown batch_size rule {spec!r}")
            size = int(value) if value.isdecimal() else 0
        else:
            mode, size = "fixed", spec
        if not is_batch_count(size):
            raise ValueError(f"batch_size requires a positive integer, got {spec!r}")
        return cls(mode, size)

    def frames(self, natoms: int) -> int:
        """Return the frame count for a rectangular batch of this atom count.

        Auto sizing rounds up to the requested atom budget. An upper bound
        rounds down but always admits at least one frame. Mixed-system
        NumPy draws count frames directly.
        """
        if self.mode in {"fixed", "mixed"}:
            return self.size
        atoms = max(1, natoms)
        if self.mode == "auto":
            return (self.size + atoms - 1) // atoms
        return max(1, self.size // atoms)


class EmptyDataGroupError(ValueError):
    """A configured data group contains no supported systems."""
