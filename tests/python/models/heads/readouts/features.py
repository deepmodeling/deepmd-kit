# SPDX-License-Identifier: LGPL-3.0-or-later
"""Node features for fitting heads, independent of the neighbor geometry."""

import numpy as np

DIM_DESCRPT = 12


def fitting_inputs() -> tuple[np.ndarray, np.ndarray]:
    """Return two frames containing both atom types in different orders."""
    descriptor = np.random.default_rng(0).normal(size=(2, 5, DIM_DESCRPT))
    atype = np.array([[0, 1, 1, 0, 0], [1, 0, 1, 1, 0]], dtype=np.int64)
    return descriptor, atype
