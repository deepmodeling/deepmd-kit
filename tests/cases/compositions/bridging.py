# SPDX-License-Identifier: LGPL-3.0-or-later

from tests.cases.model_inputs.dpa4 import (
    nio_model_config,
)

TRUNCATION = 1.05
CLAMP = 0.7
ZBL_CONFIG = {
    "type": "dpa4",
    **nio_model_config(),
    "bridging_method": "ZBL",
    "bridging_truncation": TRUNCATION,
    "bridging_clamp": CLAMP,
}
TYPE_MAP = ZBL_CONFIG["type_map"]
RCUT = ZBL_CONFIG["descriptor"]["rcut"]
