# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.neighbor.update_sel import UpdateSel as UpdateSelDP
from deepmd.execution.neighbor.statistics import (
    NeighborStat,
)


class UpdateSel(UpdateSelDP):
    """Resolve neighbor limits with device-batched distance calculations."""

    neighbor_stat = NeighborStat
