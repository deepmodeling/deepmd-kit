# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small directory and HDF5 systems with matching frame fields."""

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
    group: str = "",
) -> str:
    """Write fields in set order and return the system path for the data reader."""
    arrays = {
        f"set.{index:03d}/{key}.npy": values
        for index, fields in enumerate(sets)
        for key, values in fields.items()
    }
    if root.suffix in {".h5", ".hdf5"}:
        import h5py

        root.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(root, "a") as handle:
            system = handle.require_group(group) if group else handle
            system["type.raw"] = types
            if type_map is not None:
                system["type_map.raw"] = np.asarray(type_map, dtype="S")
            for name, array in arrays.items():
                system[name] = array
        return f"{root}#/{group}" if group else str(root)

    directory = root / group
    directory.mkdir(parents=True, exist_ok=True)
    np.savetxt(directory / "type.raw", types, fmt="%d")
    if type_map is not None:
        (directory / "type_map.raw").write_text("\n".join(type_map) + "\n")
    for name, array in arrays.items():
        path = directory / name
        path.parent.mkdir(exist_ok=True)
        np.save(path, array)
    return str(directory)
