# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve configured datasets into training, evaluation and geometry readers."""

import logging
from collections.abc import (
    Iterator,
)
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
)

import numpy as np

from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.config import (
    DataConfig,
    DataGroupConfig,
    check_type_map_consistency,
    resolve_data_groups,
)
from deepmd.data.dataset import (
    Dataset,
)
from deepmd.data.fields import (
    min_pair_dist_requirement,
)
from deepmd.data.group import (
    GroupedDataSystem,
)
from deepmd.data.paths import (
    is_lmdb,
)
from deepmd.data.sampling import (
    data_child_seeds,
)

if TYPE_CHECKING:
    from deepmd.data.lmdb.reader import (
        LmdbDataReader,
    )
    from deepmd.data.lmdb.system import (
        LmdbDataSystem,
    )
    from deepmd.data.lmdb.validation import (
        LmdbTestDataNlocView,
    )

    TestSystem = DeepmdData | LmdbTestDataNlocView

log = logging.getLogger(__name__)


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
        rank: int = 0,
        world_size: int = 1,
    ) -> "DeepmdDataSystem | LmdbDataSystem | GroupedDataSystem":
        """Build training or validation data from NPY and LMDB sources.

        Parameters
        ----------
        type_map
            Model element names in type order.
        training
            Register each group's pair-distance filter for training and statistics.
            Validation reads every selected frame without this filter.
        seed
            Seed for group selection and LMDB sampling. Distributed readers
            share a default seed so that each rank partitions the same draws.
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
        rank: int,
        world_size: int,
    ) -> "DeepmdDataSystem | LmdbDataSystem | GroupedDataSystem":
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
                    from deepmd.data.lmdb.system import (
                        LmdbDataSystem,
                    )

                    child = LmdbDataSystem(
                        dataset.index[source.indices[0]],
                        type_map,
                        batch_size=source.batch_size,
                        auto_prob_style=group.auto_prob,
                        source_index=source.indices[0],
                        seed=seed,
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
    ) -> "NeighborStatData":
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
                        from deepmd.data.lmdb.reader import (
                            LmdbDataReader,
                        )

                        reader = LmdbDataReader(path, type_map, source.batch_size)
                    if margin is not None:
                        reader.add_data_requirements([margin])
                    sources.append(reader)
        return NeighborStatData(sources, training)


def iter_test_systems(
    source: "str | DeepmdDataSystem | GroupedDataSystem | LmdbDataSystem | TestSystem",
    *,
    type_map: list[str] | None = None,
    shuffle_test: bool = False,
    numb_test: float = float("inf"),
) -> Iterator[tuple["TestSystem", str]]:
    """Yield rectangular test readers and their display names.

    A path opens one dataset in source atom order. Each distinct atom count
    in an LMDB has its own frame limit and display name. Open validation
    sources retain the frame selection and requirements bound at setup.
    """
    if not isinstance(source, str):
        systems = getattr(source, "data_systems", (source,))
        if not systems:
            raise RuntimeError(f"No test systems found in {source}.")
        for system in systems:
            if type_map:
                check_type_map_consistency([type_map, system.get_type_map()])
            yield system, system.source_name
        return

    if not is_lmdb(source):
        yield (
            DeepmdData(
                source, shuffle_test=shuffle_test, type_map=type_map, sort_atoms=False
            ),
            source,
        )
        return

    from deepmd.data.lmdb.validation import (
        LmdbTestData,
        LmdbTestDataNlocView,
    )

    data = LmdbTestData(
        source, type_map=type_map, shuffle_test=shuffle_test, max_frames=numb_test
    )
    groups = data.nloc_groups
    if not groups:
        raise RuntimeError(f"No test frames found in system {source}.")
    if len(groups) > 1:
        sizes = {n: len(indices) for n, indices in sorted(groups.items())}
        log.info("# mixed-nloc LMDB: testing %d groups: %s", len(groups), sizes)
    for nloc in sorted(groups):
        view = LmdbTestDataNlocView(data, nloc)
        yield view, view.source_name


@dataclass
class NeighborStatData:
    """Geometry sources for cutoff selection and distance calibration."""

    sources: list["DeepmdData | LmdbDataReader"]
    training: bool

    def get_ntypes(self) -> int:
        return max(source.get_ntypes() for source in self.sources)

    def get_type_map(self) -> list[str]:
        return check_type_map_consistency(
            [source.get_type_map() for source in self.sources]
        )

    def iter_neighbor_sets(
        self,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
        """Yield coordinates, atom types, optional cells and source names."""
        found = False
        for source in self.sources:
            for geometry in source.iter_neighbor_sets(training=self.training):
                found = True
                yield geometry
        if self.training and not found:
            raise RuntimeError(
                "No training frames remain for neighbor statistics. "
                "Check the minimum pair distance filter and numb_copy."
            )
