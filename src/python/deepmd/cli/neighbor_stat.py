# SPDX-License-Identifier: LGPL-3.0-or-later
"""Report the same neighborhood statistics used to set training limits."""

import logging
from importlib.util import (
    find_spec,
)

import numpy as np

from deepmd.data.sources import (
    get_neighbor_stat_data,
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
        from deepmd.dpmodel.neighbor.update_sel import (
            UpdateSel,
        )
    else:
        from deepmd.execution.neighbor.statistics import (
            UpdateSel,
        )

    data = get_neighbor_stat_data({"systems": system, "batch_size": 1}, type_map)
    if type_map is None:
        log.info("type_map: %s", data.get_type_map())
    minimum, counts = UpdateSel().get_nbor_stat(data, type_map, rcut, mixed_type)
    log.info("min_nbor_dist: %f", minimum)
    log.info("max_nbor_size: %s", counts)
    return minimum, counts
