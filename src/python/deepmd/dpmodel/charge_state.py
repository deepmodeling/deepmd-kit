# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame charge and spin multiplicity for DPA3, DPA4 and DPA4C.

Each condition selects one row of each embedding table. Host-side validation
prevents fractional indices from being truncated and out-of-bounds gathers
in compiled kernels. Configured defaults and input batches use the same
limits before tensor conversion, without device synchronization.
"""

from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    xp_asarray_nodetach,
)
from deepmd.numeric import (
    is_real_dtype,
    is_real_scalar,
)

#: Rows of the charge table, covering integer charges in ``[-100, 99]``.
CHARGE_TABLE_ROWS = 200

#: Index of the neutral charge row, so row ``CHARGE_OFFSET + Q`` holds ``Q``.
CHARGE_OFFSET = 100

#: Rows of the spin table, covering integer multiplicities below this bound.
MULTIPLICITY_TABLE_ROWS = 100

#: Half-open range of representable total charges, in units of the elementary
#: charge.
CHARGE_RANGE = (-CHARGE_OFFSET, CHARGE_TABLE_ROWS - CHARGE_OFFSET)

#: Half-open range of representable spin multiplicities.
MULTIPLICITY_RANGE = (0, MULTIPLICITY_TABLE_ROWS)

#: Name of each value of a charge state, in order, for diagnostics.
CHARGE_STATE_FIELDS = ("charge", "multiplicity")

#: Half-open row range addressed by each value of a charge state, in order.
CHARGE_STATE_TABLE_RANGES = (CHARGE_RANGE, MULTIPLICITY_RANGE)

#: Number of values in one charge state.
CHARGE_STATE_WIDTH = len(CHARGE_STATE_FIELDS)


def check_charge_state_layout(shape: tuple[int, ...], *, real: bool) -> int:
    """Count flat or frame-major pairs before reshaping or converting inputs."""
    if not real:
        raise ValueError("Charge and multiplicity must be real integers.")
    if len(shape) == 1 and shape[0] and shape[0] % CHARGE_STATE_WIDTH == 0:
        return shape[0] // CHARGE_STATE_WIDTH
    if len(shape) == 2 and shape[0] and shape[1] == CHARGE_STATE_WIDTH:
        return shape[0]
    raise ValueError(
        "Expected complete [charge, multiplicity] pairs in a flat array or "
        f"charge_spin with shape (nframes, {CHARGE_STATE_WIDTH}), got {shape}."
    )


def charge_state_values(charge_spin: Any) -> np.ndarray:
    """Keep input scalar types distinguishable until both columns are checked."""
    raw = np.asarray(
        charge_spin, dtype=None if isinstance(charge_spin, np.ndarray) else object
    )
    # NumPy promotes [False, 1] to integers and accepts numeric strings
    # when converting directly to a floating-point array.
    if raw.dtype.kind == "O" and all(map(is_real_scalar, raw.flat)):
        raw = np.asarray(raw.tolist())
    check_charge_state_layout(raw.shape, real=is_real_dtype(raw.dtype))
    return raw


def validate_charge_state(charge_spin: Any) -> list[float]:
    """Check that a frame condition addresses a row of each embedding table.

    Parameters
    ----------
    charge_spin
        One ``[charge, multiplicity]`` pair with shape (2,) or (1, 2).

    Returns
    -------
    list[float]
        The same pair, as two floats.

    Raises
    ------
    ValueError
        If the pair does not hold exactly two integral values within the
        representable ranges.
    """
    states = validate_charge_states(charge_spin)
    if states.shape[0] != 1:
        raise ValueError(
            f"Expected one [charge, multiplicity] pair, got {states.size} values."
        )
    return states[0].tolist()


def validate_charge_states(
    charge_spin: Any, *, nframes: int | None = None, width: int = CHARGE_STATE_WIDTH
) -> np.ndarray:
    """Read a batch of charge states and check the embedding indices.

    Parameters
    ----------
    charge_spin
        One ``[charge, multiplicity]`` pair per row, optionally flattened.
    nframes
        Require exactly one row per frame when supplied.
    width
        Number of columns declared by the model.

    Returns
    -------
    np.ndarray
        The validated pairs with shape (n, CHARGE_STATE_WIDTH) in float64.

    Raises
    ------
    ValueError
        If the batch is empty or incomplete, or any charge or multiplicity
        is not an integer within its table's range.
    """
    if width != CHARGE_STATE_WIDTH:
        raise ValueError(
            f"Expected charge states of width {CHARGE_STATE_WIDTH}, got {width}"
        )
    states = charge_state_values(charge_spin).reshape(-1, width)
    if nframes is not None and len(states) != nframes:
        raise ValueError(
            f"charge_spin must hold one charge state per frame: expected "
            f"{nframes} states of width {width}, got {len(states)}."
        )
    integral = np.isfinite(states) & (states == np.floor(states))
    for column, (name, (low, high)) in enumerate(
        zip(CHARGE_STATE_FIELDS, CHARGE_STATE_TABLE_RANGES, strict=True)
    ):
        values = states[:, column]
        offending = values[~integral[:, column]]
        if offending.size:
            raise ValueError(f"The {name} must be an integer, got {offending[0]!s}")
        outside = values[(values < low) | (values >= high)]
        if outside.size:
            raise ValueError(
                f"The {name} must lie in [{low}, {high}), got {outside[0]:.0f}"
            )
    return states.astype(np.float64, copy=False)


def check_charge_state_cast(values: np.ndarray, dtype: np.dtype) -> None:
    """Check indices before a narrowing reader cast can hide fractions.

    A lossless conversion defers validation to the assembled host batch.
    """
    if not np.can_cast(values.dtype, dtype):
        validate_charge_states(values)


def canonicalize_charge_spin(
    charge_spin: Array | None,
    default: list[float] | None,
    *,
    nf: int,
    ref: Array,
    cast: bool = True,
) -> Array:
    """Broadcast a validated charge and spin multiplicity to the frame axis.

    Parameters
    ----------
    charge_spin
        One pair or one pair per frame, on the same device as ``ref``.
    default
        Pair used when ``charge_spin`` is absent.
    nf
        Number of frames.
    ref
        Array that sets the namespace, dtype and device for the default.
    cast
        Whether to convert explicit pairs to the dtype of ``ref``.

    Returns
    -------
    Array
        Conditions with shape (nf, CHARGE_STATE_WIDTH).

    Raises
    ------
    ValueError
        If no condition is available or the pairs do not match the frame axis.
    """
    xp = array_api_compat.array_namespace(ref)
    if charge_spin is None:
        if default is None:
            raise ValueError(
                "This descriptor requires a frame `charge_spin` pair. "
                "Provide [charge, multiplicity] or set `default_chg_spin`."
            )
        charge_spin = xp_asarray_nodetach(
            xp, default, dtype=ref.dtype, device=array_api_compat.device(ref)
        )
    elif cast:
        charge_spin = xp.astype(charge_spin, ref.dtype, copy=False)

    if (
        charge_spin.ndim not in (1, 2)
        or charge_spin.shape[-1] != CHARGE_STATE_WIDTH
        or (charge_spin.ndim == 2 and charge_spin.shape[0] not in (1, nf))
    ):
        raise ValueError(
            "Provide one [charge, multiplicity] pair or one pair per frame "
            f"for `charge_spin`. Got shape {charge_spin.shape} for {nf} frames."
        )
    if charge_spin.ndim == 1 or charge_spin.shape[0] != nf:
        return xp.broadcast_to(charge_spin, (nf, CHARGE_STATE_WIDTH))
    return charge_spin
