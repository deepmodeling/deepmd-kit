# SPDX-License-Identifier: LGPL-3.0-or-later


def get_tols(prec: str) -> tuple[float, float]:
    """Return relative and absolute tolerances for the calculation precision."""
    if prec in ("single", "float32"):
        return 0.0, 1e-4
    if prec in ("double", "float64"):
        return 0.0, 1e-12
    raise ValueError(f"Unknown precision {prec!r}")
