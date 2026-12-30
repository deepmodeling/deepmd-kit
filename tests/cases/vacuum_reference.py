# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 with fixed atomic references and a default charge and spin state."""

import numpy as np

from .infer.dpa4_fixtures import (
    dpa4_model_config,
)

CONFIG = dpa4_model_config()
CONFIG["descriptor"].update(
    use_spin=[True, False], add_chg_spin_ebd=True, default_chg_spin=[0, 1]
)
TYPE_MAP = CONFIG["type_map"]
BIAS = np.array([[-3.0], [0.5]])
PRESET = {"energy": {"O": float(BIAS[0, 0]), "H": float(BIAS[1, 0])}}
