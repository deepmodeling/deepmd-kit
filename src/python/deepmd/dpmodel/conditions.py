# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame and atom condition defaults, layouts and boundary bindings."""

import math
from collections.abc import (
    Callable,
    Iterable,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    to_numpy_array,
)
from deepmd.dpmodel.charge_state import (
    bind_charge_spin,
    canonicalize_charge_spin,
    check_folded_charge_spin,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
    map_stat_sampler,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.atomic_model.base_atomic_model import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.descriptor.base_descriptor import (
        BaseDescriptor,
    )


def frame_default_values(default: Array | list[float] | None) -> list[float] | None:
    """Snapshot a model's frame condition without promoting mixed scalar types."""
    if default is None:
        return None
    if isinstance(default, (tuple, list)):
        return [v.item() if isinstance(v, np.generic) else v for v in default]
    return to_numpy_array(default).tolist()


def common_default(
    defaults: Iterable[Array | list[float] | None], *, continuous: bool = False
) -> Array | list[float] | None:
    """Return the shared default of the selected consumers, if any.

    Integer conditions must agree exactly. Continuous values can differ
    within floating-point tolerance. Keep the first consumer's layout.
    """
    compare = np.allclose if continuous else np.array_equal
    values = iter(defaults)
    first = next(values, None)
    if first is None:
        return None
    reference = np.asarray(frame_default_values(first), dtype=float).reshape(-1)
    for value in values:
        if value is None:
            return None
        row = np.asarray(frame_default_values(value), dtype=float).reshape(-1)
        if row.shape != reference.shape or not compare(row, reference):
            return None
    return first


def folded_charge_state(
    component: Any,
) -> tuple[tuple[float, ...] | None, ...]:
    """Return the electronic state baked into a single compressed component."""
    if component.has_chg_spin_ebd() and component.get_dim_chg_spin() == 0:
        default = frame_default_values(component.get_default_chg_spin())
        if default is None:
            return (None,)
        return (tuple(np.asarray(default, dtype=float).reshape(-1).tolist()),)
    return ()


def collect_folded_charge_states(
    children: Iterable[Any],
) -> tuple[tuple[float, ...] | None, ...]:
    """Collect distinct electronic states baked into compressed descendants."""
    states: list[tuple[float, ...] | None] = []
    for child in children:
        for state in child.folded_charge_states():
            if state not in states:
                states.append(state)
    return tuple(states)


def _unique_folded_charge_state(owner: Any) -> tuple[float, ...] | None:
    """Return the single folded charge state across descendants, or None if absent."""
    folded = owner.folded_charge_states()
    if len(folded) > 1 or (len(folded) == 1 and folded[0] is None):
        raise ValueError(
            "Compressed components are folded to conflicting charge/spin states "
            "and cannot be evaluated together."
        )
    return folded[0] if folded else None


def bind_model_charge_spin(
    owner: "BaseAtomicModel | BaseDescriptor", nframes: int, charge_spin: Array | None
) -> Array | None:
    """Verify explicit conditions before dropping inputs absent from the program."""
    if charge_spin is None:
        return None
    width = owner.get_dim_chg_spin()
    if width:
        return bind_charge_spin(charge_spin, nframes, width)
    if owner.has_chg_spin_ebd():
        folded = _unique_folded_charge_state(owner)
        assert folded is not None
        check_folded_charge_spin(charge_spin, nframes, folded)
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
    folded = _unique_folded_charge_state(owner)
    dim = owner.get_dim_chg_spin()
    if charge_spin is not None and folded is not None:
        check_folded_charge_spin(charge_spin, nf, folded)
    if dim == 0:
        return None
    return canonicalize_charge_spin(
        charge_spin,
        owner.get_default_chg_spin(),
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
        states = bind_charge_spin(values, nframes, width)
        if states is not None and not states.flags.writeable:
            states = states.copy()
        return {**row, "charge_spin": states}

    return map_stat_sampler(merged, check)


def require_calibration_fparam(
    merged: Callable[[], list[dict]] | list[dict],
) -> StatSampler:
    """Reject missing or placeholder fparam when components lack a common default."""

    def check(row: dict) -> dict:
        if row.get("fparam") is None or not bool(row.get("find_fparam", False)):
            raise ValueError(
                "Sub-models do not share a common `default_fparam`. "
                "Provide `fparam` for every calibration system."
            )
        return row

    return map_stat_sampler(merged, check)


def frame_parameter_rows(values: Array, nframes: int, width: int) -> Array | None:
    """View explicit, flat or shared frame parameters as rows.

    Return None if the input cannot represent the declared frame layout.
    """
    if width <= 0:
        raise ValueError("This model does not accept frame parameters (fparam).")
    shape = (nframes, width)
    if values.shape == shape:
        return values
    xp = array_api_compat.array_namespace(values)
    if values.shape in ((1, width), (width,)) or (values.ndim == 0 and width == 1):
        return xp.broadcast_to(values, shape)
    if values.shape == (nframes * width,):
        return xp.reshape(values, shape)
    return None


def matches_atom_layout(
    shape: tuple[int, ...], atoms: tuple[int, ...], width: int
) -> bool:
    """Match physical atom axes before packing, allowing adjacent axes to flatten.

    Rectangular batches may flatten each frame or concatenate atom rows.
    Packed batches already have a single atom axis.
    """
    if shape == (*atoms, width):
        return True
    count = math.prod(atoms)
    return shape in ((count, width), (count * width,)) or (
        len(atoms) == 2 and shape == (atoms[0], atoms[1] * width)
    )


def bind_frame_parameters(
    atomic: "BaseAtomicModel", nframes: int, fparam: Array | None
) -> Array | None:
    """Require a complete row for each frame before gathering node features."""
    if fparam is None:
        return None
    width = atomic.get_dim_fparam()
    rows = frame_parameter_rows(fparam, nframes, width)
    if rows is None:
        raise ValueError(
            f"Expected fparam with shape ({nframes}, {width}) or (1, {width}), "
            f"got {fparam.shape}."
        )
    return rows


def _check_atom_conditions(
    atomic: "BaseAtomicModel", atype: Array, aparam: Array | None, spin: Array | None
) -> None:
    """Bind explicit atom axes before any per-node reshaping."""
    if aparam is not None:
        width = atomic.get_dim_aparam()
        if width <= 0:
            raise ValueError("This model does not accept atomic parameters.")
        if not matches_atom_layout(aparam.shape, atype.shape, width):
            raise ValueError(
                f"Expected aparam with shape {(*atype.shape, width)}, got {aparam.shape}."
            )
    if spin is not None and not matches_atom_layout(spin.shape, atype.shape, 3):
        raise ValueError(
            f"Expected spin with shape {(*atype.shape, 3)}, got {spin.shape}."
        )


def bind_model_conditions(
    atomic: "BaseAtomicModel",
    atype: Array,
    nframes: int,
    *,
    fparam: Array | None = None,
    aparam: Array | None = None,
    charge_spin: Array | None = None,
    spin: Array | None = None,
) -> tuple[Array | None, Array | None]:
    """Validate raw frame and atom conditions once at a public model boundary."""
    _check_atom_conditions(atomic, atype, aparam, spin)
    return (
        bind_frame_parameters(atomic, nframes, fparam),
        bind_model_charge_spin(atomic, nframes, charge_spin),
    )
