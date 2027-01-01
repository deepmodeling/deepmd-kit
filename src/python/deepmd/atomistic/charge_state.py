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

from deepmd.tensors.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_check_all,
)
from deepmd.tensors.dtypes import (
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


def check_charge_state_rows(
    shape: tuple[int, ...],
    nframes: int,
    *,
    real: bool,
    width: int = CHARGE_STATE_WIDTH,
) -> int:
    """Validate frame-compatible charge-state dimensions, including empty batches."""
    if width != CHARGE_STATE_WIDTH:
        raise ValueError(
            f"Expected charge states of width {CHARGE_STATE_WIDTH}, got {width}"
        )
    if nframes == 0 and shape in ((0, width), (0,)):
        if not real:
            raise ValueError("Charge and multiplicity must be real integers.")
        return 0
    rows = check_charge_state_layout(shape, real=real)
    if rows not in (1, nframes):
        raise ValueError(
            f"Expected one shared charge_spin pair or {nframes} pairs, got {rows}."
        )
    return rows


def _charge_rows(
    charge_spin: Array, nframes: int, width: int = CHARGE_STATE_WIDTH
) -> Array:
    """Keep the caller's precision until validating the embedding indices."""
    if not array_api_compat.is_array_api_obj(
        charge_spin
    ) or array_api_compat.is_numpy_array(charge_spin):
        raw = np.asarray(
            charge_spin, dtype=None if isinstance(charge_spin, np.ndarray) else object
        )
        if nframes == 0 and raw.shape in ((0, width), (0,)):
            check_charge_state_rows(
                raw.shape, nframes, real=is_real_dtype(raw.dtype), width=width
            )
            return np.empty((0, width), dtype=np.float64)
        states = validate_charge_states(charge_spin, width=width)
        if states.shape[0] not in (1, nframes):
            raise ValueError(
                f"Expected one shared charge_spin pair or {nframes} pairs, "
                f"got {states.shape[0]}."
            )
        return states
    xp = array_api_compat.array_namespace(charge_spin)
    real = xp.isdtype(charge_spin.dtype, ("integral", "real floating"))
    rows = check_charge_state_rows(charge_spin.shape, nframes, real=real, width=width)
    return xp.reshape(charge_spin, (rows, width))


def check_folded_charge_spin(
    charge_spin: Array, nframes: int, folded: list[float] | tuple[float, ...]
) -> None:
    """Require every supplied pair to match the state held by the tables."""
    states = _charge_rows(charge_spin, nframes)
    # Floating scalars prevent a negative charge from wrapping to an unsigned
    # index. All valid embedding indices are exactly representable.
    xp_check_all(
        (states[:, 0] == float(folded[0])) & (states[:, 1] == float(folded[1])),
        f"The model is folded to charge_spin {list(folded)}. "
        "All supplied frames must match that state.",
    )


def bind_charge_spin(
    charge_spin: Array | None,
    nframes: int,
    width: int,
    *,
    fixed: tuple[float, float] | None = None,
) -> Array | None:
    """Check explicit table indices before casting and align them with frames.

    Direct device calls reduce validity once. Prepared batches and replay
    already carry validated indices and bypass this boundary.
    """
    if charge_spin is None or not width:
        return None
    states = _charge_rows(charge_spin, nframes, width)
    if fixed is not None:
        # Equality to an already validated state also proves index validity.
        check_folded_charge_spin(states, nframes, fixed)
    elif not array_api_compat.is_numpy_array(states):
        xp = array_api_compat.array_namespace(states)
        # A signed comparison must preserve fractional input values and
        # represent the negative lower bound for unsigned indices.
        values = states
        if xp.isdtype(values.dtype, "integral"):
            values = xp.astype(values, xp.float64)
        charge, multiplicity = values[:, 0], values[:, 1]
        low, high = CHARGE_RANGE
        first, stop = MULTIPLICITY_RANGE
        xp_check_all(
            (charge == xp.trunc(charge))
            & (charge >= low)
            & (charge < high)
            & (multiplicity == xp.trunc(multiplicity))
            & (multiplicity >= first)
            & (multiplicity < stop),
            f"The charge must be an integer in [{low}, {high}) and the "
            f"multiplicity must be an integer in [{first}, {stop}).",
        )
    if states.shape[0] == nframes:
        return states
    xp = array_api_compat.array_namespace(states)
    return xp.broadcast_to(states, (nframes, width))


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

    if charge_spin.ndim == 2 and charge_spin.shape == (nf, CHARGE_STATE_WIDTH):
        return charge_spin
    if charge_spin.shape in ((1, CHARGE_STATE_WIDTH), (CHARGE_STATE_WIDTH,)):
        return xp.broadcast_to(charge_spin, (nf, CHARGE_STATE_WIDTH))
    if charge_spin.ndim == 1 and charge_spin.shape == (nf * CHARGE_STATE_WIDTH,):
        return xp.reshape(charge_spin, (nf, CHARGE_STATE_WIDTH))
    raise ValueError(
        "Provide one [charge, multiplicity] pair or one pair per frame "
        f"for `charge_spin`. Got shape {charge_spin.shape} for {nf} frames."
    )
