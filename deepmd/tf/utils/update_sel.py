# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.neighbor.selection import (
    BaseUpdateSel,
)
from deepmd.tf.utils.neighbor_stat import (
    NeighborStat,
)


class UpdateSel(BaseUpdateSel):
    @property
    def neighbor_stat(self) -> type[NeighborStat]:
        return NeighborStat
