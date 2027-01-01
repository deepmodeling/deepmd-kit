# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small NPY systems with frame columns in source order."""

from pathlib import (
    Path,
)

import numpy as np


def write_system(
    root: Path,
    types: np.ndarray,
    sets: list[dict[str, np.ndarray]],
    *,
    type_map: list[str] | None = None,
) -> str:
    """Write fields in set order and return the system path for the data reader."""
    root.mkdir(parents=True, exist_ok=True)
    np.savetxt(root / "type.raw", types, fmt="%d")
    if type_map is not None:
        (root / "type_map.raw").write_text("\n".join(type_map) + "\n")
    for index, fields in enumerate(sets):
        directory = root / f"set.{index:03d}"
        directory.mkdir(exist_ok=True)
        for key, values in fields.items():
            np.save(directory / f"{key}.npy", values)
    return str(root)
