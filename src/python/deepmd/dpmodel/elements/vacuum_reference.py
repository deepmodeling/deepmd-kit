# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conditions for isolated-atom energy references.

Charge and spin multiplicity describe a whole frame. An isolated atom uses
the condition recorded with its preset energy or the model's default.
Native spin describes the atom's own moment. Without an explicit moment,
the reference uses the neutral ground state's unpaired-electron count.
"""

import numpy as np

from deepmd.dpmodel.elements.configuration import (
    unpaired_electrons,
)
from deepmd.dpmodel.elements.output_bias import (
    REFERENCE_CHARGE_SPIN_KEY,
    REFERENCE_SPIN_KEY,
    CanonicalBias,
)


def reference_charge_spin(
    type_map: list[str],
    preset_out_bias: CanonicalBias | None = None,
    default: list[float] | None = None,
    output: str = "energy",
) -> np.ndarray:
    """Resolve and record the frame conditions of assigned reference atoms.

    An explicit condition follows its element even when its bias is fitted.
    Only assigned rows acquire an implicit default in the stored record.

    Parameters
    ----------
    type_map
        Type names in model order.
    preset_out_bias
        Normalized preset. The resolved conditions of assigned types and
        all explicit conditions are written to its ``@charge_spin`` field.
    default
        Fallback ``[charge, multiplicity]`` for types without a named condition.
    output
        Output whose assignments determine which conditions to store.

    Returns
    -------
    np.ndarray
        Charge and multiplicity with shape (ntypes, 2).

    Raises
    ------
    ValueError
        If the table lengths differ or an assigned type has neither a
        named condition nor a default.
    """
    preset = preset_out_bias or {}
    conditions = preset.get(REFERENCE_CHARGE_SPIN_KEY, [None] * len(type_map))
    assigned = preset.get(output, [None] * len(type_map))
    if len(conditions) != len(type_map) or len(assigned) != len(type_map):
        raise ValueError(
            "the preset must hold one entry per type of the type_map "
            f"({len(type_map)}), got {len(assigned)} values and "
            f"{len(conditions)} conditions"
        )
    unnamed = [
        name
        for name, condition, entry in zip(type_map, conditions, assigned, strict=True)
        if entry is not None and condition is None
    ]
    if unnamed and default is None:
        raise ValueError(
            f"the preset assigns no charge/spin condition to the types {unnamed}, "
            "and the descriptor has no `default_chg_spin` to reference them to; "
            "name the `charge` and `multiplicity` of their isolated atoms in "
            "`preset_out_bias` or set `default_chg_spin`"
        )
    fallback = [0.0, 1.0] if default is None else default
    dense = np.array(
        [fallback if condition is None else condition for condition in conditions],
        dtype=np.float64,
    ).reshape(len(type_map), 2)
    if preset_out_bias is not None:
        preset_out_bias[REFERENCE_CHARGE_SPIN_KEY] = [
            row.tolist() if entry is not None or condition is not None else None
            for row, entry, condition in zip(dense, assigned, conditions, strict=True)
        ]
    return dense


def reference_spin(
    type_map: list[str], preset_out_bias: CanonicalBias | None = None
) -> np.ndarray:
    """Spin vector of the isolated atom that every type is referenced to.

    The energy of an isolated atom depends on its spin moment, so the
    reference atom carries the moment its preset energy belongs to.

    Parameters
    ----------
    type_map : list[str]
        Name of every type.
    preset_out_bias : CanonicalBias, optional
        Normalized preset bias of the atomic model. A type whose entry names
        a spin moment takes that magnitude, in the units of the spin input;
        every other type takes the unpaired-electron count of the neutral
        ground-state atom, in Bohr magnetons, and is named by its element
        symbol.

    Returns
    -------
    np.ndarray
        Spin vectors with shape (ntypes, 3), directed along ``z``; the energy
        of an isolated atom does not depend on the direction.

    Raises
    ------
    ValueError
        If a type without a named moment is not named by an element symbol.
    """
    moments = (preset_out_bias or {}).get(REFERENCE_SPIN_KEY, [None] * len(type_map))
    unnamed = [
        name for name, moment in zip(type_map, moments, strict=True) if moment is None
    ]
    ground = dict(zip(unnamed, unpaired_electrons(unnamed).tolist(), strict=True))
    spin = np.zeros((len(type_map), 3), dtype=np.float64)
    spin[:, 2] = [
        ground[name] if moment is None else moment
        for name, moment in zip(type_map, moments, strict=True)
    ]
    return spin
