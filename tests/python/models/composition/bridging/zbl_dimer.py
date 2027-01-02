# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np

from tests.cases.compositions.bridging import (
    TRUNCATION,
    TYPE_MAP,
)
from tests.cases.reference.physics.zbl import (
    ZBLReference,
)


def periodic_zbl_dimer() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Only the image one cell away along the first lattice vector contributes."""
    coord = np.array([[[0.5, 0.0, 0.0], [7.5, 0.0, 0.0]]])
    box = np.array([[[8.0, 0.0, 0.0], [1.0, 8.0, 0.0], [0.0, 1.0, 8.0]]])
    energy = ZBLReference(TYPE_MAP, TRUNCATION).pair(1.0, 0, 1)
    assert energy > 1e-3
    return coord, np.array([[0, 1]]), box, energy
