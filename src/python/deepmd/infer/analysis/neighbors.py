# SPDX-License-Identifier: LGPL-3.0-or-later
"""Report the same neighborhood statistics used to set training limits."""

import logging
from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)

import numpy as np

from deepmd.data.npy.source import (
    NpySource,
)
from deepmd.data.reading.dataset import (
    Dataset,
    open_dataset,
)
from deepmd.data.reading.fields import (
    check_type_map_consistency,
)
from deepmd.data.reading.geometry import (
    GeometryWindow,
    lmdb_windows,
    npy_windows,
)
from deepmd.data.reading.paths import (
    system_files,
)
from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.log_file import (
    log_destinations,
)

log = logging.getLogger(__name__)


@dataclass
class _Survey:
    """Inspect original geometries without sampling weights or label requirements."""

    dataset: Dataset
    type_map: list[str] | None

    def get_ntypes(self) -> int:
        if self.type_map:
            return len(self.type_map)
        return max(source.ntypes or 0 for source in self.dataset.index)

    def iter_neighbor_sets(self) -> Iterator[GeometryWindow]:
        target = tuple(self.type_map) if self.type_map else None
        for index, source in enumerate(self.dataset.index):
            if isinstance(source, NpySource):
                yield from npy_windows(self.dataset, index, target)
            else:
                yield from lmdb_windows(source, source.index.decoder(self.type_map))


def neighbor_stat(
    *,
    system: str,
    rcut: float,
    type_map: list[str] | None,
    mixed_type: bool = False,
) -> tuple[float, np.ndarray]:
    """Report neighbor statistics over the systems below a path.

    Parameters
    ----------
    system : str
        Directory or data container to search.
    rcut : float
        Neighbor cutoff in Å.
    type_map : list[str] or None
        Elements in counting order. The default follows the input data.
    mixed_type : bool
        Count neighbors of all types together.

    Returns
    -------
    float
        Minimum pair distance in Å, capped at 10 Å.
    np.ndarray
        Maximum neighbor counts with shape (ntypes,) or (1,) for mixed types.
    """
    from deepmd.execution.geometry.statistics import (
        NeighborStat,
    )

    with open_dataset(system) as dataset:
        if logs := log_destinations():
            paths = (str(path) for path in dataset.paths)
            check_output_paths(logs, system_files(paths, outputs=logs))
        log.info(
            "Surveying %d data sources without training filters.", len(dataset.index)
        )
        if type_map is None:
            names = check_type_map_consistency(
                [list(source.type_map or ()) for source in dataset.index]
            )
            log.info("Type map: %s", names)
        survey = _Survey(dataset, type_map)
        return NeighborStat.measure(survey, type_map, rcut, mixed_type)
