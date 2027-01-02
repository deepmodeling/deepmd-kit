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

from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.dpmodel.conditions.charge_state import (
    bind_model_charge_spin,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
    map_stat_sampler,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )


def condition_specs(
    fparam: int, aparam: int, *, charge_spin: bool, spin: bool
) -> dict[str, QuantitySpec]:
    """Describe fitting and spin inputs independently of network construction."""
    conditions = {}
    if fparam:
        conditions["fparam"] = QuantitySpec((fparam,))
    if aparam:
        conditions["aparam"] = QuantitySpec(("atom", aparam))
    if charge_spin:
        conditions["charge_spin"] = QuantitySpec((2,), "1", value_kind="index")
    if spin:
        conditions["spin"] = QuantitySpec(("atom", "xyz"), "μB")
    return conditions


def shared_condition_width(name: str, widths: Iterable[tuple[str, int]]) -> int:
    """Only terms consuming a shared parameter constrain its channel count."""
    consumers = [(term, width) for term, width in widths if width]
    dimensions = {width for _, width in consumers}
    if len(dimensions) > 1:
        raise ValueError(
            f"LinearAtomicModel sub-models disagree on the {name} dimension: "
            + ", ".join(f"{term}={width}" for term, width in consumers)
        )
    return next(iter(dimensions), 0)


def frame_default_values(default: Array | list[float] | None) -> list[float] | None:
    """Snapshot a model's frame condition without promoting mixed scalar types."""
    if default is None:
        return None
    if isinstance(default, (tuple, list)):
        return [v.item() if isinstance(v, np.generic) else v for v in default]
    return to_numpy_array(default).tolist()


def _charge_pair(default: Array | list[float]) -> tuple[float, float]:
    """Read one validated pair from a flat or single-row frame default."""
    values = frame_default_values(default)
    assert values is not None
    if len(values) == 1:
        values = values[0]
    charge, multiplicity = values
    return float(charge), float(multiplicity)


def common_default(
    defaults: Iterable[Array | list[float] | None], *, continuous: bool = False
) -> Array | list[float] | None:
    """Return the shared default of the selected consumers, if any.

    Integer conditions must agree exactly. Continuous values can differ
    within floating-point tolerance. Keep the first consumer's layout.
    """
    values = iter(defaults)
    first = next(values, None)
    if first is None:
        return None
    if not continuous:
        pair = _charge_pair(first)
        for value in values:
            if value is None or _charge_pair(value) != pair:
                return None
        return first
    reference = np.asarray(frame_default_values(first), dtype=float).reshape(-1)
    for value in values:
        if value is None:
            return None
        row = np.asarray(frame_default_values(value), dtype=float).reshape(-1)
        if row.shape != reference.shape or not np.allclose(row, reference):
            return None
    return first


def folded_charge_state(
    component: Any,
) -> tuple[tuple[float, ...] | None, ...]:
    """Return the electronic state baked into a single compressed component."""
    if component.has_chg_spin_ebd() and component.get_dim_chg_spin() == 0:
        default = component.get_default_chg_spin()
        if default is None:
            return (None,)
        return (_charge_pair(default),)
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
