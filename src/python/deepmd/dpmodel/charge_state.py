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


def _check_states(states: np.ndarray) -> None:
    """Check the integer indices and ranges of both embedding tables.

    Each column is checked across the batch. Non-finite values fail the
    integer check before the range check formats the invalid index.

    Parameters
    ----------
    states : np.ndarray
        Charge states with shape (n, CHARGE_STATE_WIDTH).

    Raises
    ------
    ValueError
        If any value is not an integer inside its table's row range.
    """
    integral = np.isfinite(states) & (states == np.floor(states))
    for column, (name, (low, high)) in enumerate(
        zip(CHARGE_STATE_FIELDS, CHARGE_STATE_TABLE_RANGES, strict=True)
    ):
        values = states[:, column]
        offending = values[~integral[:, column]]
        if offending.size:
            raise ValueError(f"The {name} must be an integer, got {offending[0]}")
        outside = values[(values < low) | (values >= high)]
        if outside.size:
            raise ValueError(
                f"The {name} must lie in [{low}, {high}), got {outside[0]:.0f}"
            )


def validate_charge_state(charge_spin: Any) -> list[float]:
    """Check that a frame condition addresses a row of each embedding table.

    Parameters
    ----------
    charge_spin
        A pair ``[charge, multiplicity]``, in any sequence form.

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
    raw = np.asarray(charge_spin, dtype=object)
    if any(isinstance(v, (bool, np.bool_)) for v in raw.flat):
        raise ValueError(
            f"Charge and multiplicity must be integers, got {charge_spin!r}."
        )
    values = np.asarray(raw, dtype=np.float64)
    if values.size != CHARGE_STATE_WIDTH:
        raise ValueError(
            f"Expected one [charge, multiplicity] pair, got {values.size} values."
        )
    states = values.reshape(1, CHARGE_STATE_WIDTH)
    _check_states(states)
    return states[0].tolist()


def validate_charge_states(charge_spin: Any) -> np.ndarray:
    """Read a batch of charge states and check the embedding indices.

    Parameters
    ----------
    charge_spin
        One ``[charge, multiplicity]`` pair per frame, in any shape holding a
        whole number of pairs.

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
    values = np.asarray(charge_spin, dtype=np.float64)
    if values.size == 0 or values.size % CHARGE_STATE_WIDTH:
        raise ValueError(
            "Expected one or more complete [charge, multiplicity] pairs, "
            f"got {values.size} values."
        )
    states = values.reshape(-1, CHARGE_STATE_WIDTH)
    _check_states(states)
    return states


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
