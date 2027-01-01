# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic two-atom systems for adaptation tests."""

from pathlib import (
    Path,
)

import numpy as np


def write_system(
    root: Path,
    *,
    nframes: int = 3,
    elements: tuple[str, str] = ("H", "O"),
    **columns: np.ndarray,
) -> Path:
    """Write a single DeePMD set with the requested labels or geometry."""
    folder = root / "set.000"
    folder.mkdir(parents=True)
    (root / "type.raw").write_text("0\n1\n")
    (root / "type_map.raw").write_text("\n".join(elements) + "\n")
    coords = np.zeros((nframes, 6))
    coords[:, 3] = np.linspace(1.0, 1.5, nframes)
    box = np.tile((10 * np.eye(3)).ravel(), (nframes, 1))
    for name, values in {"coord": coords, "box": box, **columns}.items():
        np.save(folder / f"{name}.npy", values)
    return root
