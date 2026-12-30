# SPDX-License-Identifier: LGPL-3.0-or-later
"""NiO model with explicit short-range truncation and contact scaling."""

import numpy as np

from ..reference.zbl import (
    ZBLReference,
)
from .dpa4 import (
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


def periodic_zbl_dimer() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Only the image one cell away along the first lattice vector contributes."""
    coord = np.array([[[0.5, 0.0, 0.0], [7.5, 0.0, 0.0]]])
    box = np.array([[[8.0, 0.0, 0.0], [1.0, 8.0, 0.0], [0.0, 1.0, 8.0]]])
    energy = ZBLReference(TYPE_MAP, TRUNCATION).pair(1.0, 0, 1)
    assert energy > 1e-3
    return coord, np.array([[0, 1]]), box, energy
