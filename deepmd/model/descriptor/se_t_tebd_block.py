# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.descriptor.se_t_tebd import (
    DescrptBlockSeTTebd as DescrptBlockSeTTebdDP,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
)


class DescrptBlockSeTTebd(DescriptorModule, DescrptBlockSeTTebdDP):
    """Three-body embedding block shared by SE-T-TEBD and DPA2."""

    _pair_exclude_mask_cls = PairExcludeMask
