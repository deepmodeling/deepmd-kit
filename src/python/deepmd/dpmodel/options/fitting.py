# SPDX-License-Identifier: LGPL-3.0-or-later
"""Output dimensions, names and frame conditions for fitting networks."""

from numbers import (
    Integral,
)

import numpy as np

from deepmd.dpmodel.precision import (
    get_xp_precision,
)
from deepmd.numeric import (
    is_real_scalar,
)


def valid_hidden_widths(neuron: list[int], *, allow_auto: bool = False) -> bool:
    """Hidden layers need positive widths after resolving automatic sizes."""
    return all(
        isinstance(width, Integral)
        and not isinstance(width, bool)
        and width >= (0 if allow_auto else 1)
        for width in neuron
    )


def default_fparam_array(
    default_fparam: list[float] | None, numb_fparam: int, precision: str
) -> np.ndarray | None:
    """Check the frame width and representability in fitting precision."""
    if default_fparam is None:
        return None
    if not all(map(is_real_scalar, default_fparam)):
        raise ValueError(
            f"default_fparam must contain real numbers, got {default_fparam}."
        )
    with np.errstate(over="ignore"):
        values = np.array(default_fparam, dtype=get_xp_precision(np, precision.lower()))
    if values.shape != (numb_fparam,):
        raise ValueError(
            f"Expected default_fparam with shape ({numb_fparam},), got {values.shape}."
        )
    if not np.isfinite(values).all():
        raise ValueError(
            f"default_fparam must be finite in {precision}, got {default_fparam}."
        )
    return values


def valid_output_width(width: object) -> bool:
    """Readout components occupy a nonempty output axis."""
    return isinstance(width, Integral) and not isinstance(width, bool) and width > 0


def check_property_name(name: str) -> None:
    """Reserve atom validity and frame counts for model metadata."""
    if name in {"mask", "n_node"}:
        raise ValueError(f"property_name {name!r} is reserved for model metadata.")
