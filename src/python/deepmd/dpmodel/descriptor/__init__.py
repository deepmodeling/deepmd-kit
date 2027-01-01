# SPDX-License-Identifier: LGPL-3.0-or-later
from .base_descriptor import (
    BaseDescriptor,
)
from .dpa1 import (
    DescrptDPA1,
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
from .se_atten_v2 import (
    DescrptSeAttenV2,
)
from .se_e2_a import (
    DescrptSeA,
)
from .se_r import (
    DescrptSeR,
)
from .se_t import (
    DescrptSeT,
)
from .se_t_tebd import (
    DescrptSeTTebd,
)
from .unimol import (
    DescrptUniMol,
)

BUILTIN_DESCRIPTORS = frozenset(BaseDescriptor.get_plugins().values())

__all__ = [
    "BUILTIN_DESCRIPTORS",
    "BaseDescriptor",
    "DescrptDPA1",
    "DescrptDPA2",
    "DescrptDPA3",
    "DescrptDPA4",
    "DescrptDPA4C",
    "DescrptHybrid",
    "DescrptSeA",
    "DescrptSeAttenV2",
    "DescrptSeR",
    "DescrptSeT",
    "DescrptSeTTebd",
    "DescrptUniMol",
]
