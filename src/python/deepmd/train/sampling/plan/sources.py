# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind ordered source groups and sampling policies to shared datasets."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.config.sources import (
    BatchRule,
    BatchSize,
    DataConfig,
    EmptyDataGroupError,
)
from deepmd.data.reading.dataset import (
    Dataset,
)
from deepmd.data.reading.paths import (
    DatasetFormat,
    is_lmdb,
    process_systems,
)
from deepmd.train.options.data import (
    data_group_configs,
)
from deepmd.train.sampling.delivery.fields import (
    min_pair_dist_requirement,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdData,
    DeepmdDataSystem,
)
from deepmd.train.sampling.plan.group import (
    GroupedDataSystem,
    iter_data_sources,
)
from deepmd.train.sampling.plan.rng import (
    data_child_seeds,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.data.lmdb.batch import (
        LmdbTestDataNlocView,
    )
    from deepmd.data.reading.fields import (
        DataRequirementItem,
        SampledFrameTransform,
    )
    from deepmd.train.prepare.neighbors import (
        NeighborStatData,
    )
    from deepmd.train.sampling.lmdb.stream import (
        LmdbDataSystem,
    )

log = logging.getLogger(__name__)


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

    def sources(self, dataset: Dataset | None = None) -> list[DataSourceConfig]:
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
    dataset: Dataset | None = None,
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
            else np.loadtxt(Path(path) / "type.raw", ndmin=1).size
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


def bind_batches(
    data: Any,
    requirements: list[DataRequirementItem],
    *,
    ragged: bool,
    transform: SampledFrameTransform | None,
) -> bool:
    """Bind fields, frame transforms and layout before planning a sampling pass.

    Each source already owns its group's filter. Transform streams follow
    the expanded source order before any size filtering.
    """
    data.add_data_requirements(requirements)
    for source in iter_data_sources(data):
        if transform is not None:
            install = getattr(source, "set_frame_transform", None)
            if install is None:
                raise ValueError(
                    f"{type(source).__name__} cannot apply the required "
                    f"per-frame transform {type(transform).__name__}."
                )
            install(transform.for_source(source.source_index))
        set_layout = getattr(source, "use_ragged_batches", None)
        if set_layout is not None:
            set_layout(ragged)
    return data.pair_filter_enabled


def lmdb_plan_settings(data: Any) -> tuple[dict[str, Any], ...]:
    """Identify each shared LMDB pass independently of local consumption.

    After binding labels and layout, compare the same grouping, packing and
    shuffle settings used for restart. Each rank can be at a different pass
    or offset because task selection and distance filtering are local.
    """
    from deepmd.train.sampling.lmdb.stream import (
        LmdbDataSystem,
    )

    plans = []
    for source in iter_data_sources(data):
        if isinstance(source, LmdbDataSystem):
            state = source.state_dict()
            plans.append({**state["config"], "seed": state["seed"]})
    return tuple(plans)


if TYPE_CHECKING:
    TestSystem = DeepmdData | LmdbTestDataNlocView


@dataclass(frozen=True)
class DataSelection:
    """Bind the input systems and their sampling rules for one data split.

    Discovery is deferred until a reader or workflow needs the paths. The
    geometry survey and the batch reader share each group's filtered sources.
    Output checks protect every discovered system, including those whose
    type files were read only to determine eligibility.
    """

    config: DataConfig

    @cached_property
    def groups(self) -> list[DataGroupConfig]:
        return resolve_data_groups(self.config)

    @property
    def systems(self) -> list[str]:
        return [path for group in self.groups for path in group.systems]

    def open(
        self,
        type_map: list[str] | None,
        *,
        training: bool = True,
        seed: int | None = None,
        lmdb_seed: int | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> DeepmdDataSystem | LmdbDataSystem | GroupedDataSystem:
        """Build training or validation data from NPY and LMDB sources.

        Parameters
        ----------
        type_map
            Model element names in type order.
        training
            Register each group's pair-distance filter for training and statistics.
            Validation reads every selected frame without this filter.
        seed
            Local seed for group selection. Defaults to zero on multiple ranks.
        lmdb_seed
            Shared seed for the global order of batches within each LMDB.
            Defaults to ``seed`` when all readers use the same seed.
        rank
            Index of the current process in the LMDB sampler.
        world_size
            Number of processes sharing LMDB draws. NPY readers
            use the process-local data random generator.

        Returns
        -------
        DeepmdDataSystem or LmdbDataSystem or GroupedDataSystem
            A single data system or a group with the same batch, statistics,
            and sampling interfaces.
        """
        if seed is None and world_size > 1:
            seed = 0
        # The configuration has already expanded each root and preserved
        # explicit repetitions. Discovering these paths a second time would
        # also reinsert descendants of systems that contain other systems.
        paths = tuple(Path(path).absolute() for path in self.systems)
        with ExitStack() as rollback:
            dataset = rollback.enter_context(Dataset(paths))
            sampler = self._bind_sources(
                dataset,
                type_map,
                training=training,
                seed=seed,
                lmdb_seed=seed if lmdb_seed is None else lmdb_seed,
                rank=rank,
                world_size=world_size,
            )
            sampler.owned_dataset = dataset
            rollback.pop_all()
        return sampler

    def _bind_sources(
        self,
        dataset: Dataset,
        type_map: list[str] | None,
        *,
        training: bool,
        seed: int | None,
        lmdb_seed: int | None,
        rank: int,
        world_size: int,
    ) -> DeepmdDataSystem | LmdbDataSystem | GroupedDataSystem:
        """Assign separate cursors to all occurrences in the indexed snapshot."""
        groups = self.groups
        sources = [group.sources(dataset) for group in groups]
        selectors = int(len(groups) > 1) + sum(len(items) > 1 for items in sources)
        seeds = iter(data_child_seeds(seed, selectors))
        group_sources = []
        arrays = []
        for group, items in zip(groups, sources, strict=True):
            margin = (
                min_pair_dist_requirement(group.min_pair_dist) if training else None
            )
            children = []
            for source in items:
                if source.format == "deepmd":
                    child = DeepmdDataSystem(
                        systems=dataset,
                        batch_size=source.batch_size,
                        type_map=type_map,
                        sys_probs=group.sys_probs,
                        auto_prob_style=group.auto_prob or "prob_sys_size",
                        source_indices=source.indices,
                    )
                    arrays.append(child)
                else:
                    from deepmd.train.sampling.lmdb.stream import (
                        LmdbDataSystem,
                    )

                    child = LmdbDataSystem(
                        dataset.index[source.indices[0]],
                        type_map,
                        batch_size=source.batch_size,
                        auto_prob_style=group.auto_prob,
                        source_index=source.indices[0],
                        seed=lmdb_seed,
                        rank=rank,
                        world_size=world_size,
                    )
                if margin is not None:
                    child.add_data_requirements([margin])
                children.append(child)
            # Only the full group must contain a sampleable source. Array
            # runs separated by an LMDB may individually have no copies.
            if not any(child.get_model_sampling_size() for child in children):
                raise ValueError("No frames remain after size and numb_copy filtering.")
            group_sources.append(children)

        ntypes = max(
            source.get_ntypes() for children in group_sources for source in children
        )
        for source in arrays:
            source.sys_ntypes = ntypes
        datasets = [
            (
                children[0]
                if len(children) == 1
                else GroupedDataSystem(
                    children,
                    [None] * len(children),
                    seed=next(seeds),
                    uniform=group.auto_prob == "prob_uniform",
                )
            )
            for group, children in zip(groups, group_sources, strict=True)
        ]
        return (
            datasets[0]
            if len(datasets) == 1
            else GroupedDataSystem(
                datasets, [group.prob for group in groups], seed=next(seeds)
            )
        )

    def neighbor_data(
        self, type_map: list[str] | None, *, training: bool = True
    ) -> NeighborStatData:
        """Select training geometries or survey the original structures for the CLI."""
        sources = []
        for group in self.groups:
            margin = (
                min_pair_dist_requirement(group.min_pair_dist) if training else None
            )
            for source in group.sources():
                for path in source.systems:
                    if source.format == "deepmd":
                        reader = DeepmdData(path, type_map=type_map)
                    else:
                        from deepmd.train.sampling.lmdb.plan import (
                            LmdbDataReader,
                        )

                        reader = LmdbDataReader(path, type_map, source.batch_size)
                    if margin is not None:
                        reader.add_data_requirements([margin])
                    sources.append(reader)
        from deepmd.train.prepare.neighbors import (
            NeighborStatData,
        )

        return NeighborStatData(sources, training)
