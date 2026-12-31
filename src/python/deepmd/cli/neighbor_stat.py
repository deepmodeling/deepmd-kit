# SPDX-License-Identifier: LGPL-3.0-or-later
"""Report the same neighborhood statistics used to set training limits."""

import logging
from importlib.util import (
    find_spec,
)

import numpy as np

from deepmd.data.paths import (
    system_files,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.files import (
    check_output_paths,
)
from deepmd.loggers import (
    log_destinations,
)

log = logging.getLogger(__name__)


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
    if find_spec("torch") is None:
        from deepmd.dpmodel.neighbor.neighbor_stat import (
            NeighborStat,
        )
    else:
        from deepmd.execution.neighbor.statistics import (
            NeighborStat,
        )

    selection = DataSelection({"systems": system, "batch_size": 1})
    if logs := log_destinations():
        check_output_paths(logs, system_files(selection.systems, outputs=logs))
    data = selection.neighbor_data(type_map, training=False)
    if type_map is None:
        log.info("Type map: %s", data.get_type_map())
    return NeighborStat.measure(data, type_map, rcut, mixed_type)
