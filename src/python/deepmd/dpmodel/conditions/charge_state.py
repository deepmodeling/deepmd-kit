# SPDX-License-Identifier: LGPL-3.0-or-later
"""Embedding tables and electronic conditions for DPA models."""

from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
)

import array_api_compat
import numpy as np

from deepmd.atomistic.charge_state import (
    CHARGE_RANGE,
    MULTIPLICITY_RANGE,
    bind_charge_spin,
    broadcast_charge_spin,
    check_folded_charge_spin,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
    map_stat_sampler,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.descriptor.representation.backbone import (
        BaseDescriptor,
    )

#: Row of the neutral state in the charge embedding table.
CHARGE_OFFSET = -CHARGE_RANGE[0]

#: One row per representable integer charge.
CHARGE_TABLE_ROWS = CHARGE_RANGE[1] - CHARGE_RANGE[0]

#: Multiplicities index the spin table directly.
MULTIPLICITY_TABLE_ROWS = MULTIPLICITY_RANGE[1]


class ChargeStateSource(Protocol):
    """The current restriction and the electronic state of each folded reader."""

    fixed_charge_spin: tuple[float, float] | None

    def get_dim_chg_spin(self) -> int: ...

    def folded_charge_states(self) -> tuple[tuple[float, ...] | None, ...]: ...


def frame_table_indices(charge_spin: Array) -> tuple[Array, Array]:
    """Map frame conditions to charge and multiplicity embedding rows."""
    xp = array_api_compat.array_namespace(charge_spin)
    charge = xp.astype(charge_spin[:, 0], xp.int64) + CHARGE_OFFSET
    multiplicity = xp.astype(charge_spin[:, 1], xp.int64)
    return charge, multiplicity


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
            xp, default, dtype=ref.dtype, device=ref.device
        )
    elif cast:
        charge_spin = xp.astype(charge_spin, ref.dtype, copy=False)

    return broadcast_charge_spin(charge_spin, nf, xp)


def _unique_folded_charge_state(owner: Any) -> tuple[float, ...] | None:
    """Return the single folded charge state across descendants, or None if absent."""
    folded = owner.folded_charge_states()
    if len(folded) > 1 or (len(folded) == 1 and folded[0] is None):
        raise ValueError(
            "Compressed components are folded to conflicting charge/spin states "
            "and cannot be evaluated together."
        )
    fixed = getattr(owner, "fixed_charge_spin", None)
    if folded and fixed is not None and folded[0] != fixed:
        raise ValueError(
            f"Tables folded to charge_spin {folded[0]} conflict with "
            f"the fixed charge_spin {fixed}."
        )
    return folded[0] if folded else None


def bind_folded_charge_spin(
    owner: "ChargeStateSource | BaseDescriptor", nframes: int, charge_spin: Array | None
) -> Array | None:
    """Verify the current tables and keep explicit rows for any dynamic reader."""
    folded = _unique_folded_charge_state(owner)
    if folded is not None and charge_spin is not None:
        check_folded_charge_spin(charge_spin, nframes, folded)
    return charge_spin if owner.get_dim_chg_spin() else None


def bind_model_charge_spin(
    owner: "BaseAtomicModel | BaseDescriptor", nframes: int, charge_spin: Array | None
) -> Array | None:
    """Verify explicit conditions before dropping inputs absent from the program."""
    if charge_spin is None and getattr(owner, "fixed_charge_spin", None) is None:
        return None
    width = owner.get_dim_chg_spin()
    if width:
        return bind_charge_spin(
            charge_spin, nframes, width, fixed=getattr(owner, "fixed_charge_spin", None)
        )
    if owner.has_chg_spin_ebd():
        return bind_folded_charge_spin(owner, nframes, charge_spin)
    return None


def resolve_composition_charge_spin(
    owner: Any,
    charge_spin: Array | None,
    nf: int,
    ref: Array,
) -> Array | None:
    """Resolve one shared charge/spin condition across runtime and folded children."""
    if not owner.has_chg_spin_ebd():
        return charge_spin
    charge_spin = bind_folded_charge_spin(owner, nf, charge_spin)
    if not owner.get_dim_chg_spin():
        return None
    return canonicalize_charge_spin(
        charge_spin,
        owner.get_default_chg_spin() if charge_spin is None else None,
        nf=nf,
        ref=ref,
        cast=False,
    )


def require_calibration_charge_spin(
    owner: Any,
    merged: Callable[[], list[dict]] | list[dict],
) -> StatSampler:
    """Align the electronic state before sampling children or splitting frames."""
    folded = _unique_folded_charge_state(owner)
    width = owner.get_dim_chg_spin()
    need_explicit = owner.get_default_chg_spin() is None

    def check(row: dict) -> dict:
        supplied = (
            row.get("charge_spin") if bool(row.get("find_charge_spin", True)) else None
        )
        if supplied is None:
            if need_explicit and np.any(to_numpy_array(row["atype"]) >= 0):
                raise ValueError(
                    "Components do not share a common `default_chg_spin`. "
                    "Provide `charge_spin` for every calibration system."
                )
            return row
        nframes = row["coord"].shape[0]
        values = to_numpy_array(supplied)
        if folded is not None:
            check_folded_charge_spin(values, nframes, folded)
        return {**row, "charge_spin": bind_charge_spin(values, nframes, width)}

    return map_stat_sampler(merged, check)
