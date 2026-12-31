# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve configured datasets into training, evaluation and geometry readers."""

import logging
from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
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
    check_type_map_consistency,
    resolve_data_groups,
    resolve_data_sources,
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


def get_data(
    jdata: DataConfig,
    type_map: list[str] | None,
    *,
    training: bool = True,
    seed: int | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> "DeepmdDataSystem | LmdbDataSystem | GroupedDataSystem":
    """Build training or validation data from NPY, HDF5 and LMDB sources.

    Parameters
    ----------
    jdata
        A data dictionary or a nonempty list of group dictionaries.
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
        Number of processes sharing LMDB draws. Directory and HDF5 readers
        use the process-local data random generator.

    Returns
    -------
    DeepmdDataSystem or LmdbDataSystem or GroupedDataSystem
        A single data system or a group with the same batch, statistics,
        and sampling interfaces.
    """
    if seed is None and world_size > 1:
        seed = 0
    groups = resolve_data_groups(jdata)
    resolved = [resolve_data_sources(group) for group in groups]
    selectors = int(len(groups) > 1) + sum(len(sources) > 1 for sources in resolved)
    seeds = iter(data_child_seeds(seed, selectors))
    group_sources = []
    arrays = []
    for group, sources in zip(groups, resolved, strict=True):
        margin = min_pair_dist_requirement(group.min_pair_dist) if training else None
        children = []
        for source in sources:
            if source.format == "deepmd":
                child = DeepmdDataSystem(
                    systems=list(source.systems),
                    batch_size=source.batch_size,
                    type_map=type_map,
                    sys_probs=group.sys_probs,
                    auto_prob_style=group.auto_prob or "prob_sys_size",
                )
                arrays.append(child)
            else:
                from deepmd.data.lmdb.system import (
                    LmdbDataSystem,
                )

                child = LmdbDataSystem(
                    source.systems[0],
                    type_map,
                    batch_size=source.batch_size,
                    auto_prob_style=group.auto_prob,
                    seed=seed,
                    rank=rank,
                    world_size=world_size,
                )
            if margin is not None:
                child.add_data_requirements([margin])
            children.append(child)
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
        for system in getattr(source, "data_systems", (source,)):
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

    @property
    def system_dirs(self) -> list[str]:
        """Return the selected NPY directories, HDF5 groups and LMDB paths."""
        return [path for source in self.sources for path in source.system_dirs]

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


def get_neighbor_stat_data(
    jdata: DataConfig, type_map: list[str] | None, *, training: bool = True
) -> NeighborStatData:
    """Select training geometries or survey the original structures for the CLI."""
    sources = []
    for group in resolve_data_groups(jdata):
        margin = min_pair_dist_requirement(group.min_pair_dist) if training else None
        for source in resolve_data_sources(group):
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
