# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.descriptor.se_atten_v2 import DescrptSeAttenV2 as DescrptSeAttenV2DP
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DPA1Common,
)


@BaseDescriptor.register("se_atten_v2")
@torch_module
class DescrptSeAttenV2(DPA1Common, DescrptSeAttenV2DP):
    """Stripped DPA1 descriptor with smooth type embedding."""
