# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-type output biases and the isolated-atom states they reference.

Assignments are stored as nested Python lists in model type order. An
assigned output requires entries for all observed, non-excluded types.
Other outputs remain eligible for statistical calibration.
"""

import json
from collections.abc import (
    Callable,
    Iterable,
    Sequence,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)

# Each key has one entry per type. Outputs use nested lists, spin moments
# use scalars, and charge and spin multiplicity form a two-value list.
CanonicalBias = dict[str, Sequence[list[Any] | float | None]]

REFERENCE_SPIN_KEY = "@spin"
REFERENCE_CHARGE_SPIN_KEY = "@charge_spin"
_REFERENCE_KEYS = (REFERENCE_SPIN_KEY, REFERENCE_CHARGE_SPIN_KEY)


BUNDLED_TABLES_FILE = Path(__file__).with_name("preset_out_bias_tables.json")


def bundled_preset_out_bias_tables() -> dict[str, dict[str, Any]]:
    """Preset tables shipped with the package, keyed by table name.

    The database file holds one entry per table name with the ``source`` of
    the table and its ``values`` keyed by element symbol; the bundled entries
    are tables of isolated-atom energies in eV.

    Returns
    -------
    dict[str, dict[str, Any]]
        For every table name, its values keyed by element symbol.
    """
    with open(BUNDLED_TABLES_FILE) as stream:
        database = json.load(stream)
    return {name: entry["values"] for name, entry in database.items()}


def add_type_bias(value: Array, atype: Array, bias: Array, std: Array) -> Array:
    """Shift each atomic output by the bias of its type without rescaling it."""
    return value + bias[atype]


def _split_entry(key: str, entry: Any) -> tuple[Any, float | None, list[float] | None]:
    """Split a preset entry into its value and the conditions named with it.

    Parameters
    ----------
    key
        Output name of the entry, for diagnostics.
    entry
        A value, or a dict holding the value under ``value``, optionally the
        magnitude of the spin moment under ``spin`` and optionally the charge
        and spin multiplicity of the atom under ``charge`` and
        ``multiplicity``.

    Returns
    -------
    tuple[Any, float | None, list[float] | None]
        The value, the moment and the charge/spin condition, None for those
        the entry does not name.

    Raises
    ------
    ValueError
        If a dict entry holds no ``value``, holds another field, names a
        moment that is not a finite non-negative number, or names only one of
        ``charge`` and ``multiplicity`` or a condition no table represents.
    """
    if not isinstance(entry, dict):
        return entry, None, None
    if entry.get("value") is None or set(entry) - {
        "value",
        "spin",
        "charge",
        "multiplicity",
    }:
        raise ValueError(
            f"preset_out_bias['{key}'] entry {entry!r} must hold 'value' and "
            "optionally 'spin', 'charge' and 'multiplicity'"
        )
    charge, multiplicity = entry.get("charge"), entry.get("multiplicity")
    if (charge is None) != (multiplicity is None):
        raise ValueError(
            f"preset_out_bias['{key}'] entry {entry!r} names only one of "
            "'charge' and 'multiplicity'"
        )
    condition = (
        None if charge is None else validate_charge_state([charge, multiplicity])
    )
    return entry["value"], _check_moment(entry.get("spin")), condition


def _check_moment(moment: Any) -> float | None:
    """Validate the magnitude of a spin moment, None for an absent one."""
    if moment is None:
        return None
    if isinstance(moment, bool) or not isinstance(moment, (int, float)):
        raise ValueError(
            f"the spin moment of a preset entry must be a number, got {moment!r}"
        )
    if not np.isfinite(moment) or moment < 0:
        raise ValueError(
            "the spin moment of a preset entry is a finite non-negative "
            f"magnitude, got {moment!r}"
        )
    return float(moment)


def canonical_bias(
    preset_out_bias: dict[str, Any] | None,
    type_map: list[str],
) -> CanonicalBias | None:
    """Normalize the ``preset_out_bias`` model option into per-type entries.

    Parameters
    ----------
    preset_out_bias
        The preset bias of the atomic outputs, keyed by output name. Every value
        is a sequence with one entry per type or a dictionary keyed by
        element name. None leaves a type unassigned. Elements outside
        ``type_map`` are ignored in dictionaries. An entry is a
        number, a nested list or array of the output shape, or a dict holding
        such a value under ``value``, optionally the magnitude of the spin
        moment of the isolated atom the value belongs to under ``spin``, and
        optionally that atom's condition under ``charge`` and
        ``multiplicity``. The normalized form is accepted as well, so the
        function is idempotent.
    type_map
        Element names of the model, indexed by type.

    Returns
    -------
    CanonicalBias or None
        For every output, one entry per type of ``type_map``: None for a type
        without preset, otherwise the preset as a nested list of floats with
        at least one dimension. When an entry names a spin moment, the key
        :data:`REFERENCE_SPIN_KEY` holds one magnitude per type, None for a
        type that names none; when an entry names a charge/spin condition,
        :data:`REFERENCE_CHARGE_SPIN_KEY` holds it per type the same way.
        None if no preset is given.

    Raises
    ------
    ValueError
        If a value is neither a sequence with one entry per type nor a
        dictionary of element values, if an entry is not entirely
        finite and numeric, or if the entries of a type name different spin
        moments or charge/spin conditions.
    """
    if preset_out_bias is None:
        return None
    normalized: CanonicalBias = {}
    moments = [
        _check_moment(moment)
        for moment in preset_out_bias.get(REFERENCE_SPIN_KEY, [None] * len(type_map))
    ]
    if len(moments) != len(type_map):
        raise ValueError(
            f"preset_out_bias['{REFERENCE_SPIN_KEY}'] must hold one spin moment "
            f"per type of the type_map ({len(type_map)}), got {len(moments)}"
        )
    conditions: list[list[float] | None] = [
        None if condition is None else validate_charge_state(condition)
        for condition in preset_out_bias.get(
            REFERENCE_CHARGE_SPIN_KEY, [None] * len(type_map)
        )
    ]
    if len(conditions) != len(type_map):
        raise ValueError(
            "preset_out_bias"
            f"['{REFERENCE_CHARGE_SPIN_KEY}'] must hold one condition per type of "
            f"the type_map ({len(type_map)}), got {len(conditions)}"
        )
    for key, spec in preset_out_bias.items():
        if key in _REFERENCE_KEYS:
            continue
        if isinstance(spec, dict):
            entries = [spec.get(name) for name in type_map]
        elif isinstance(spec, (list, tuple, np.ndarray)) and len(spec) == len(type_map):
            entries = list(spec)
        else:
            raise ValueError(
                f"preset_out_bias['{key}'] must be a list with one entry per type "
                f"of the type_map ({len(type_map)}) or a dict keyed by element name, "
                f"got {spec!r}"
            )
        values = []
        for index, entry in enumerate(entries):
            entry, moment, condition = _split_entry(key, entry)
            if moment is not None:
                if moments[index] not in (None, moment):
                    raise ValueError(
                        f"the entries of type '{type_map[index]}' name the spin "
                        f"moments {moments[index]} and {moment}"
                    )
                moments[index] = moment
            if condition is not None:
                if conditions[index] not in (None, condition):
                    raise ValueError(
                        f"the entries of type '{type_map[index]}' name the "
                        f"charge/spin conditions {conditions[index]} and "
                        f"{condition}"
                    )
                conditions[index] = condition
            if entry is None:
                values.append(None)
                continue
            for number in np.asarray(entry, dtype=object).flat:
                if isinstance(number, (bool, np.bool_)):
                    raise ValueError(
                        f"Boolean preset value {entry!r} for output {key!r}."
                    )
                if isinstance(number, (complex, np.complexfloating)):
                    raise ValueError(
                        f"Complex preset value {entry!r} for output {key!r}."
                    )
            try:
                value = np.atleast_1d(np.array(entry, dtype=np.float64))
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"unsupported value {entry!r} in preset_out_bias['{key}']: "
                    "expected a number or a nested list of numbers"
                ) from err
            if not np.isfinite(value).all():
                raise ValueError(
                    f"preset_out_bias['{key}'] entry {entry!r} must be assigned "
                    "completely with finite values; a type is either preset "
                    "or left unassigned"
                )
            values.append(value.tolist())
        normalized[key] = values
    if any(moment is not None for moment in moments):
        normalized[REFERENCE_SPIN_KEY] = moments
    if any(condition is not None for condition in conditions):
        normalized[REFERENCE_CHARGE_SPIN_KEY] = conditions
    return normalized


def remap_preset_out_bias(
    preset_out_bias: CanonicalBias | None,
    remap_index: list[int],
) -> CanonicalBias | None:
    """Reorder the per-type entries of a normalized preset bias onto a new type map.

    Parameters
    ----------
    preset_out_bias
        Normalized preset bias on the old type map.
    remap_index
        For every new type, the index of the type in the old type map, or a
        negative index for a type absent from the old type map, as returned by
        :func:`deepmd.dpmodel.elements.type_map.source_rows_for_target_types`.

    Returns
    -------
    CanonicalBias or None
        The preset bias on the new type map; a new type is unassigned.
    """
    if preset_out_bias is None:
        return None
    return {
        key: [entries[i] if i >= 0 else None for i in remap_index]
        for key, entries in preset_out_bias.items()
    }


def project_preset_out_bias(
    preset: dict[str, Any] | None, source: list[str], target: list[str]
) -> CanonicalBias | None:
    """Map an external preset to a component's element or site order.

    Positional values and reference conditions belong to the source map.
    Additional elements and virtual sites have no corresponding assignment.
    """
    values = canonical_bias(preset, source)
    if values is None or source == target:
        return values
    return remap_preset_out_bias(values, source_rows_for_target_types(source, target))


def check_preset_out_bias(
    preset_out_bias: CanonicalBias | None,
    keys: list[str],
    distinguish_types: bool | None = None,
) -> None:
    """Validate a normalized preset bias against the outputs of a model.

    Parameters
    ----------
    preset_out_bias
        Normalized preset bias, or None.
    keys
        Names of the model outputs that carry a bias.
    distinguish_types
        Whether the output statistics of the model resolve atom types, or None
        while this is not yet known. A preset assigns the bias of individual
        types and therefore requires type-resolved statistics.

    Raises
    ------
    ValueError
        If the preset names an output the model does not produce, or assigns
        a type while the statistics do not distinguish types.
    """
    if preset_out_bias is None:
        return
    outputs = set(preset_out_bias) - set(_REFERENCE_KEYS)
    unknown = sorted(outputs - set(keys))
    if unknown:
        raise ValueError(
            f"preset_out_bias names the outputs {unknown} which the model does "
            f"not produce; its outputs are {keys}"
        )
    assigned = any(preset_assigns(preset_out_bias, key) for key in outputs)
    if assigned and distinguish_types is False:
        raise ValueError(
            "preset_out_bias assigns the bias of individual atom types, but the "
            "output statistics of this model do not distinguish atom types"
        )


def preset_assigns(preset_out_bias: CanonicalBias | None, key: str) -> bool:
    """Return whether any atom type has a preset value for this output."""
    entries = (preset_out_bias or {}).get(key)
    return entries is not None and any(entry is not None for entry in entries)


def make_preset_out_bias(
    ntypes: int,
    ibias: Sequence[list | np.ndarray | float | None] | np.ndarray,
) -> np.ndarray | None:
    """Assemble the preset bias of one output into a per-type array.

    Parameters
    ----------
    ntypes
        The number of atom types.
    ibias
        One entry per type: None for a type without preset, otherwise a nested
        list or array of the output shape. For an assembled array with shape
        (ntypes, ...), the values and locations of NaNs are preserved.

    Returns
    -------
    np.ndarray or None
        Array of shape (ntypes, *(odim0, odim1, ...)) with NaN for the types
        without preset, or None if no type is assigned.

    Raises
    ------
    ValueError
        If ``ibias`` does not have one entry per type.
    """
    if len(ibias) != ntypes:
        raise ValueError(f"Expected {ntypes} preset bias entries, got {len(ibias)}.")
    first = next((entry for entry in ibias if entry is not None), None)
    if first is None:
        return None
    missing = np.full_like(first, np.nan, dtype=np.float64)
    return np.asarray([missing if entry is None else entry for entry in ibias])


def preset_type_check(
    preset_out_bias: CanonicalBias | None,
    type_map: list[str],
    keys: list[str],
    excluded_types: Iterable[int],
) -> Callable[[np.ndarray], None] | None:
    """Bind a coverage check for partial presets in model type order.

    A finite statistics sample cannot establish that an unassigned element
    never occurs. Check the types of each consumed batch on the host. Fully
    covered outputs and outputs fitted from data require no per-batch work.
    """
    if not preset_out_bias:
        return None
    excluded = set(excluded_types)
    missing = {}
    for key in keys:
        if not preset_assigns(preset_out_bias, key):
            continue
        # The final slot accepts the reader's -1 padding index.
        gaps = [
            value is None and i not in excluded
            for i, value in enumerate(preset_out_bias[key])
        ]
        if any(gaps):
            missing[key] = np.asarray([*gaps, False])
    if not missing:
        return None

    def check(atype: np.ndarray) -> None:
        for key, mask in missing.items():
            absent = mask[atype]
            if absent.any():
                names = [type_map[i] for i in np.unique(atype[absent])]
                raise ValueError(
                    f"preset_out_bias[{key!r}] is missing values for observed, "
                    f"non-excluded elements {names}."
                )

    return check


def preset_out_bias_rows(
    preset_out_bias: CanonicalBias,
    type_map: list[str],
    observed_types: list[str],
    stored_bias: np.ndarray,
    keys: list[str],
    sizes: list[int],
    keep_unassigned: bool,
    excluded_types: Iterable[int] = (),
) -> dict[str, np.ndarray]:
    """Expand the preset into the per-type bias rows of every assigned output.

    Parameters
    ----------
    preset_out_bias
        Normalized preset bias.
    type_map
        Element names of the model, indexed by type.
    observed_types
        Element names that occur in the data whose bias is being set; names
        outside ``type_map`` are ignored.
    stored_bias
        Stored output bias with shape (n_out, ntypes, max_size); the output
        ``keys[i]`` occupies ``stored_bias[i, :, :sizes[i]]``.
    keys
        Output names in the order of the first axis of ``stored_bias``.
    sizes
        Flattened size of every output.
    keep_unassigned
        Whether a type without preset keeps its stored bias; otherwise its
        bias is zero.
    excluded_types
        Types whose atomic contribution is excluded from the outputs, such as
        the virtual types of a spin model; they need no preset.

    Returns
    -------
    dict[str, np.ndarray]
        For every output with at least one assigned type, the rows with shape
        (ntypes, size).

    Raises
    ------
    ValueError
        If a type that occurs in the data has no preset for an assigned
        output.
    """
    ntypes = len(type_map)
    check = preset_type_check(preset_out_bias, type_map, keys, excluded_types)
    if check is not None and observed_types:
        observed = set(observed_types)
        indices = [i for i, name in enumerate(type_map) if name in observed]
        check(np.asarray(indices, dtype=np.intp))
    rows = {}
    for idx, (key, size) in enumerate(zip(keys, sizes, strict=True)):
        preset = make_preset_out_bias(ntypes, preset_out_bias.get(key, [None] * ntypes))
        if preset is None:
            continue
        preset = preset.reshape(ntypes, size)
        unassigned = np.isnan(preset).any(axis=1)
        fill = stored_bias[idx, :, :size] if keep_unassigned else np.zeros_like(preset)
        rows[key] = np.where(unassigned[:, None], fill, preset)
    return rows


def recover_nonfinite_preset_bias(
    preset_out_bias: CanonicalBias,
    type_map: list[str],
    stored_bias: np.ndarray,
    keys: list[str],
    sizes: list[int],
) -> dict[str, np.ndarray]:
    """Recover non-finite stored cells from presets without fixing fitted outputs.

    Parameters
    ----------
    preset_out_bias
        Normalized checkpoint preset. Unassigned cells cannot be recovered.
    type_map
        Element names in stored type order, including types absent from data.
    stored_bias
        Stored bias with shape (n_out, ntypes, max_size).
    keys
        Output names in stored order.
    sizes
        Flattened size of each output.

    Returns
    -------
    dict[str, np.ndarray]
        Changed output rows. All finite stored cells are preserved.
    """
    preset_rows = preset_out_bias_rows(
        preset_out_bias, type_map, [], stored_bias, keys, sizes, keep_unassigned=True
    )
    recovered = {}
    for index, (key, size) in enumerate(zip(keys, sizes, strict=True)):
        if key not in preset_rows:
            continue
        stored = stored_bias[index, :, :size]
        replacement = preset_rows[key]
        mask = ~np.isfinite(stored) & np.isfinite(replacement)
        if np.any(mask):
            recovered[key] = np.where(mask, replacement, stored)
    return recovered


def override_assigned_bias(
    bias: np.ndarray,
    assigned_bias: np.ndarray | None,
) -> np.ndarray:
    """Replace the rows of the assigned types by their assigned values.

    Parameters
    ----------
    bias
        Computed bias with shape (ntypes, ...).
    assigned_bias
        Assigned bias with the same number of elements, where the rows of the
        unassigned types hold NaN, or None.

    Returns
    -------
    np.ndarray
        The bias with the assigned rows overridden, in the shape of ``bias``.
    """
    if assigned_bias is None:
        return bias
    ntypes = bias.shape[0]
    assigned = np.asarray(assigned_bias).reshape(ntypes, -1)
    mask = ~np.isnan(assigned).any(axis=1)
    result = bias.reshape(ntypes, -1).copy()
    result[mask] = assigned[mask]
    return result.reshape(bias.shape)
