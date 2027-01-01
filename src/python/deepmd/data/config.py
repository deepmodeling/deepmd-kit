# SPDX-License-Identifier: LGPL-3.0-or-later
"""Format-independent configuration of training data groups."""

import logging
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.data.paths import (
    DatasetFormat,
    is_lmdb,
    process_systems,
)
from deepmd.data.sampling import (
    group_probabilities,
    process_sys_probs,
    sampling_blocks,
)
from deepmd.files.paths import (
    DPPath,
)
from deepmd.numeric import (
    is_finite_number,
)

if TYPE_CHECKING:
    from deepmd.data.dataset import (
        Dataset,
    )

type DataConfig = Mapping[str, Any] | list[Mapping[str, Any]]
type BatchSize = int | str | list[int]
log = logging.getLogger(__name__)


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


def check_type_map_consistency(type_maps: Sequence[list[str] | None]) -> list[str]:
    """Return the longest mutually consistent type map."""
    result: list[str] = []
    for type_map in type_maps:
        if type_map is None:
            continue
        for index, (first, other) in enumerate(zip(result, type_map, strict=False)):
            if first != other:
                raise RuntimeError(
                    f"Type index {index} maps to both {first!r} and {other!r}. "
                    "Pass dataset paths with a common model.type_map to remap elements."
                )
        if len(type_map) > len(result):
            result = list(type_map)
    return result


def data_group_configs(config: DataConfig) -> list[Mapping[str, Any]]:
    """Validate groups and probabilities, returning a single mapping as a list."""
    groups = [config] if isinstance(config, Mapping) else config
    if not isinstance(groups, list) or not groups:
        raise ValueError(
            "Data configuration must be a dictionary or a nonempty list of dictionaries."
        )
    if any(not isinstance(group, Mapping) for group in groups):
        raise ValueError("Every data group must be a dictionary.")
    for index, group in enumerate(groups):
        batch_size = group.get("batch_size", "auto")
        if isinstance(batch_size, str):
            BatchRule.parse(batch_size)
        else:
            counts = batch_size if isinstance(batch_size, list) else [batch_size]
            if not counts or not all(map(is_batch_count, counts)):
                raise ValueError(
                    f"Data group {index} batch_size requires a positive integer "
                    f"per system, got {batch_size!r}."
                )
        threshold = group.get("min_pair_dist", 0.0)
        if not is_finite_number(threshold):
            raise ValueError(
                f"Data group {index} min_pair_dist must be finite, got {threshold!r}."
            )
        weights = group.get("sys_probs")
        style = group.get("auto_prob")
        if weights is not None:
            # Actual batch counts only determine how unassigned systems
            # share the remainder after discovery.
            process_sys_probs(weights, [1] * len(weights))
        elif style not in (None, "prob_uniform", "prob_sys_size"):
            sampling_blocks(style)
    group_probabilities([1] * len(groups), [group.get("prob") for group in groups])
    return groups


@dataclass(frozen=True)
class DataSourceConfig:
    """One native batch stream within a configured group."""

    format: DatasetFormat
    systems: tuple[str, ...]
    batch_size: BatchSize
    indices: tuple[int, ...]


@dataclass(frozen=True)
class DataGroupConfig:
    """One configured group after recursive dataset discovery.

    ``prob`` controls the whole group's batch-selection probability.
    ``auto_prob`` and ``sys_probs`` retain their native within-group
    semantics. An LMDB's internal system numbering is local to that file;
    custom ``auto_prob`` rules therefore require a single LMDB source.
    """

    systems: tuple[str, ...]
    batch_size: BatchSize
    auto_prob: str | None
    sys_probs: list[float] | None
    prob: float | None
    min_pair_dist: float
    offset: int

    def sources(self, dataset: "Dataset | None" = None) -> list[DataSourceConfig]:
        """Preserve source order for both training draws and calibration scans.

        Consecutive array systems share a selector. Each LMDB retains its
        own frame index and batch plan, including any size filtering.
        """
        sources = []
        start = 0
        while start < len(self.systems):
            path = self.systems[start]
            stop = start + 1
            size = self.batch_size
            if is_lmdb(path):
                if isinstance(size, list):
                    size = size[start]
                sources.append(
                    DataSourceConfig("lmdb", (path,), size, (self.offset + start,))
                )
            else:
                while stop < len(self.systems) and not is_lmdb(self.systems[stop]):
                    stop += 1
                if isinstance(size, list):
                    size = size[start:stop]
                source = array_source(
                    self.systems[start:stop],
                    size,
                    offset=self.offset + start,
                    dataset=dataset,
                )
                if source.systems:
                    sources.append(source)
            start = stop
        if not sources:
            raise ValueError(
                f"No system left in data group after applying {self.batch_size!r}."
            )
        return sources


def array_source(
    systems: Sequence[str],
    batch_size: BatchSize,
    *,
    offset: int = 0,
    dataset: "Dataset | None" = None,
) -> DataSourceConfig:
    """Resolve the retained array systems before assigning probabilities.

    A ``filter:N`` budget applies to whole systems. Sampling probabilities
    and block ranges refer to the retained systems in their original order.
    """
    if not isinstance(batch_size, str) or not batch_size.startswith("filter:"):
        return DataSourceConfig(
            "deepmd",
            tuple(systems),
            batch_size,
            tuple(range(offset, offset + len(systems))),
        )
    rule = BatchRule.parse(batch_size)
    retained = []
    indices = []
    sizes = []
    for index, path in enumerate(systems, start=offset):
        natoms = (
            dataset.index[index].slot_counts
            if dataset is not None
            else (DPPath(path) / "type.raw").load_txt(ndmin=1).size
        )
        if natoms <= rule.size:
            retained.append(path)
            indices.append(index)
            sizes.append(rule.frames(natoms))
    removed = len(systems) - len(retained)
    if removed:
        log.warning("Removed %d systems with more than %d atoms.", removed, rule.size)
    return DataSourceConfig("deepmd", tuple(retained), sizes, tuple(indices))


def resolve_data_groups(
    config: DataConfig,
    *,
    formats: tuple[DatasetFormat, ...] = ("deepmd", "lmdb"),
) -> list[DataGroupConfig]:
    """Resolve every group's paths and validate format-dependent options."""
    result = []
    offset = 0
    for index, group in enumerate(data_group_configs(config)):
        if "systems" not in group:
            raise ValueError(f"Data group {index} is missing required field 'systems'.")
        roots = (
            [group["systems"]]
            if isinstance(group["systems"], str)
            else group["systems"]
        )
        if "lmdb" not in formats and any(is_lmdb(path) for path in roots):
            raise ValueError("LMDB input is outside the requested dataset formats.")
        systems = process_systems(
            group["systems"], group.get("rglob_patterns"), formats=formats
        )
        if not systems:
            raise EmptyDataGroupError(
                f"Data group {index} contains no supported data systems."
            )
        if any(is_lmdb(path) for path in systems):
            if len(systems) > 1 and group.get("auto_prob", "prob_sys_size") not in (
                "prob_sys_size",
                "prob_uniform",
            ):
                raise ValueError(
                    f"Data group {index} expands to multiple sources including LMDB, "
                    "so auto_prob must be prob_sys_size or prob_uniform. "
                    "Use separate training_data groups "
                    "to configure each LMDB's internal system probabilities."
                )
            if group.get("sys_probs") is not None:
                raise ValueError(
                    f"Data group {index} includes LMDB, "
                    "so sys_probs is not supported. Use training_data groups with prob "
                    "to assign source probabilities."
                )
        batch_size = group.get("batch_size", "auto")
        if isinstance(batch_size, list) and len(batch_size) != len(systems):
            raise ValueError(
                f"Data group {index} has {len(systems)} expanded systems but "
                f"{len(batch_size)} batch_size entries."
            )
        result.append(
            DataGroupConfig(
                systems=tuple(systems),
                batch_size=batch_size,
                auto_prob=group.get("auto_prob"),
                sys_probs=group.get("sys_probs"),
                prob=group.get("prob"),
                min_pair_dist=float(group.get("min_pair_dist", 0.0)),
                offset=offset,
            )
        )
        offset += len(systems)
    return result
