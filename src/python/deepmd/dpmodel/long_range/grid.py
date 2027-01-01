# SPDX-License-Identifier: LGPL-3.0-or-later
"""Grid parameters of periodic long-range interactions."""

import math

import numpy as np

from deepmd.atomistic.cell import (
    check_periodic_cells,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    k_grid_bounds_of_cells,
    validate_k_grid_bounds,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)


def periodic_options(config: dict) -> dict:
    """Select cell and grid parameters shared by configuration and model records."""
    keys = (
        "periodic",
        "kspace_tolerance",
        "k_grid_mode",
        "k_grid_bounds",
        "decouple_k_grid",
        "pme_spacing",
        "pme_order",
    )
    return {key: config[key] for key in keys if key in config}


def default_mesh_spacing(k_max: float) -> float:
    """Use three quarters of the Nyquist spacing in Å at the selected cutoff."""
    return 0.75 * math.pi / k_max


def grid_bounds(mode: str, bounds: list[int] | None) -> np.ndarray | None:
    """Reserve a fixed-shape checkpoint buffer only for the fixed method."""
    if mode != "fixed":
        if bounds is not None:
            raise ValueError(
                "`k_grid_bounds` is only meaningful with `k_grid_mode='fixed'`"
            )
        return None
    if bounds is None:
        # The all-zero sentinel marks an unsized buffer until calibration.
        return np.zeros(3, dtype=np.int64)
    values = validate_k_grid_bounds(bounds)
    if not np.any(values):
        raise ValueError(
            "`k_grid_bounds` must be three non-negative integers, not "
            f"all zero, got {bounds}"
        )
    return values


def sampled_grid_bounds(sampled: list[dict], k_max: float) -> np.ndarray:
    """Validate the shared integer table after combining per-axis maxima."""
    bounds = None
    for frame in sampled:
        box = frame.get("box")
        if box is None:
            continue
        # Nonperiodic frames may carry a zero cell in mixed batches.
        cells = to_numpy_array(box).reshape(-1, 3, 3)
        cells = cells[cells.any(axis=(1, 2))]
        if not len(cells):
            continue
        periodic = check_periodic_cells(cells)
        frame_max = np.max(k_grid_bounds_of_cells(periodic, k_max), axis=0)
        bounds = frame_max if bounds is None else np.maximum(bounds, frame_max)
    if bounds is None:
        raise ValueError(
            "No sampled frame contains a cell. Supply periodic frames "
            "or set `k_grid_bounds`."
        )
    return validate_k_grid_bounds(bounds)
