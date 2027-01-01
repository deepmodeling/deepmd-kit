# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 with fixed atomic references and a default charge and spin state."""

import numpy as np

from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)

CONFIG = dpa4_model_config()
CONFIG["descriptor"].update(
    use_spin=[True, False], add_chg_spin_ebd=True, default_chg_spin=[0, 1]
)
TYPE_MAP = CONFIG["type_map"]
PRESET = {"energy": {"O": -3.0, "H": 0.5}}
BIAS = np.array([[PRESET["energy"][element]] for element in TYPE_MAP])
