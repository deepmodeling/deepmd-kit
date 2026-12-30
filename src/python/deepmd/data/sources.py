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

log = logging.getLogger(__name__)


def get_data(
    jdata: DataConfig,
    type_map: list[str] | None,
    *,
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
    needs_composition = len(groups) > 1 or any(
        len(group.systems) > 1 and any(is_lmdb(path) for path in group.systems)
        for group in groups
    )
    seeds = (
        iter(data_child_seeds(seed, len(groups) + 1)) if needs_composition else iter(())
    )
    group_sources = []
    arrays = []
    for group in groups:
        sources = resolve_data_sources(group)
        children = []
        for source in sources:
            if source.format == "deepmd":
                child = DeepmdDataSystem(
                    systems=list(source.systems),
                    batch_size=source.batch_size,
                    test_size=1,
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
            children.append(child)
        group_sources.append(children)

    if len({source.mixed_type for source in arrays}) > 1:
        raise ValueError("All NumPy data systems must agree on mixed_type.")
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
    source: "str | DeepmdDataSystem | GroupedDataSystem | LmdbDataSystem | DeepmdData | LmdbTestDataNlocView",
    *,
    type_map: list[str] | None = None,
    shuffle_test: bool = False,
    numb_test: float = float("inf"),
) -> Iterator[tuple["DeepmdData | LmdbTestDataNlocView", str]]:
    """Yield rectangular test readers and their display names.

    A path opens one dataset in source atom order. Each distinct atom count
    in an LMDB has its own frame limit and display name. Open validation
    sources retain the frame selection and requirements bound at setup.
    """
    if not isinstance(source, str):
        systems = getattr(source, "data_systems", None)
        if systems is None:
            yield source, ""
        else:
            for system in systems:
                yield system, ""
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
        label = f"{source} [nloc={nloc}]" if len(groups) > 1 else source
        yield LmdbTestDataNlocView(data, nloc), label


@dataclass
class NeighborStatData:
    """Geometry sources for cutoff selection and distance calibration."""

    sources: list["DeepmdDataSystem | LmdbDataReader"]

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
        for source in self.sources:
            yield from source.iter_neighbor_sets()


def get_neighbor_stat_data(
    jdata: DataConfig, type_map: list[str] | None
) -> NeighborStatData:
    """Apply the configured dataset and size filters to geometry sources."""
    sources = []
    for group in resolve_data_groups(jdata):
        for source in resolve_data_sources(group):
            if source.format == "deepmd":
                sources.append(
                    DeepmdDataSystem(
                        list(source.systems),
                        source.batch_size,
                        1,
                        type_map=type_map,
                    )
                )
            else:
                from deepmd.data.lmdb.reader import (
                    LmdbDataReader,
                )

                sources.append(
                    LmdbDataReader(source.systems[0], type_map, source.batch_size)
                )
    return NeighborStatData(sources)
