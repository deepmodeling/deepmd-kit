# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.descriptor.se_atten_v2 import DescrptSeAttenV2 as DescrptSeAttenV2DP
from deepmd.model.descriptor.dpa1 import (
    DPA1Common,
)


class DescrptSeAttenV2(DPA1Common, DescrptSeAttenV2DP):
    """Stripped DPA1 descriptor with smooth type embedding."""
