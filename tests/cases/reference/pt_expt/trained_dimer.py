# SPDX-License-Identifier: LGPL-3.0-or-later
"""Five C-N frames in the original pt_expt order and precision."""

from pathlib import (
    Path,
)

import numpy as np

SOURCE = Path(__file__).with_name("trained.pt")


def load_dimer() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Decode the archived v3 CPU predictions on the complete five-frame batch.

    Coordinates and row-major cells are in angstrom. Energies and virials
    are in eV and forces in eV/angstrom. The two types are shared by all
    frames. Each call returns independent arrays.
    """
    shapes = {
        "coord": (5, 2, 3),
        "atype": (2,),
        "box": (5, 9),
        "energy": (5, 1),
        "force": (5, 2, 3),
        "virial": (5, 9),
    }
    with np.load(SOURCE.with_suffix(".npz")) as archive:
        assert set(archive.files) == shapes.keys()
        arrays = dict(archive)
    for name, shape in shapes.items():
        value = arrays[name]
        assert value.shape == shape, name
        assert value.dtype == (np.int32 if name == "atype" else np.float64), name
        assert np.isfinite(value).all(), name
    np.testing.assert_array_equal(arrays["atype"], [0, 1])
    expected = {
        "energy": arrays["energy"][:, 0],
        "force": arrays["force"],
        "virial": arrays["virial"].reshape(5, 3, 3),
    }
    return arrays["coord"], arrays["atype"], arrays["box"].reshape(5, 3, 3), expected
