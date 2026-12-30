# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np


def _periodic_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A compact cluster (all atoms within rcut of each other) in a large triclinic cell."""
    box = np.array([[9.0, 0.4, 0.0], [0.0, 8.5, 0.3], [0.0, 0.0, 9.5]])
    rng = np.random.default_rng(7)
    coord = 3.0 + rng.uniform(0.0, 1.4, (6, 3))
    atype = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)
    return coord[None], atype[None], box[None]
