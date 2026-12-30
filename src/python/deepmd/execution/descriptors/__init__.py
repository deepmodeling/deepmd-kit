# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind portable descriptors to implementations with trainable state."""

from deepmd.dpmodel import descriptor as dp

from .base_descriptor import (
    BaseDescriptor,
)
from .dpa1 import (
    DescrptDPA1,
    DescrptSeAttenV2,
)
from .dpa2 import (
    DescrptDPA2,
)
from .dpa3 import (
    DescrptDPA3,
)
from .dpa4 import (
    DescrptDPA4,
)
from .dpa4c import (
    DescrptDPA4C,
)
from .hybrid import (
    DescrptHybrid,
)
from .se import (
    DescrptSeA,
    DescrptSeR,
    DescrptSeT,
)
from .se_t_tebd import (
    DescrptSeTTebd,
)
from .unimol import (
    DescrptUniMol,
)

BaseDescriptor._implementations = {
    dp.DescrptDPA1: DescrptDPA1,
    dp.DescrptDPA2: DescrptDPA2,
    dp.DescrptDPA3: DescrptDPA3,
    dp.DescrptDPA4: DescrptDPA4,
    dp.DescrptDPA4C: DescrptDPA4C,
    dp.DescrptHybrid: DescrptHybrid,
    dp.DescrptSeA: DescrptSeA,
    dp.DescrptSeAttenV2: DescrptSeAttenV2,
    dp.DescrptSeR: DescrptSeR,
    dp.DescrptSeT: DescrptSeT,
    dp.DescrptSeTTebd: DescrptSeTTebd,
    dp.DescrptUniMol: DescrptUniMol,
}
