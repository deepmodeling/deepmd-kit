# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve named and file-based output bias tables at the input boundary."""

import json
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from functools import (
    cache,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

from deepmd.dpmodel.elements.output_bias import (
    canonical_bias,
)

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


def load_preset_out_bias_table(spec: str) -> dict[str, Any]:
    """Look up a preset table by its bundled name or read it from a JSON file.

    Parameters
    ----------
    spec
        The name of a bundled table, or the path of a JSON file keyed by
        element name, relative to the working directory or absolute. A
        bundled name takes precedence.

    Returns
    -------
    dict[str, Any]
        The table, mapping element names to preset values.

    Raises
    ------
    ValueError
        If ``spec`` is neither a bundled table nor an existing file, or if the
        file does not hold a JSON object.
    """
    tables = bundled_preset_out_bias_tables()
    if spec in tables:
        return tables[spec]
    if not Path(spec).is_file():
        raise ValueError(
            f"the preset_out_bias table {spec!r} is neither one of the bundled "
            f"tables {sorted(tables)} nor an existing JSON file"
        )
    with open(spec) as stream:
        table = json.load(stream)
    if not isinstance(table, dict):
        raise ValueError(
            f"the preset_out_bias table {spec!r} must be a JSON object keyed by "
            f"element name, got {type(table).__name__}"
        )
    return table


def _resolve_tables(
    preset: dict[str, Any],
    read: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Expand table references into independently owned element entries."""
    return {
        key: deepcopy(read(spec)) if isinstance(spec, str) else spec
        for key, spec in preset.items()
    }


def resolve_preset_out_bias_tables(model_config: dict[str, Any]) -> dict[str, Any]:
    """Embed named or file-based tables throughout one model configuration.

    Each distinct table is read once. Task branches and composition terms
    own independent copies. A string naming a shared preset is resolved by
    multi-task preprocessing, outside the output table itself.
    """
    read = cache(load_preset_out_bias_table)

    def resolve(model: dict[str, Any]) -> dict[str, Any]:
        preset = model.get("preset_out_bias")
        if isinstance(preset, dict) and any(
            isinstance(spec, str) for spec in preset.values()
        ):
            model = {**model, "preset_out_bias": _resolve_tables(preset, read)}
        if "model_dict" in model:
            branches = {key: resolve(task) for key, task in model["model_dict"].items()}
            model = {**model, "model_dict": branches}
        if "models" in model:
            model = {**model, "models": [resolve(term) for term in model["models"]]}
        return model

    return resolve(model_config)


def normalize_preset_out_bias(
    preset_out_bias: dict[str, Any] | None,
    type_map: list[str],
) -> dict[str, list[list | None]] | None:
    """Resolve external table names and project their entries into model order."""
    if preset_out_bias is None:
        return None
    resolved = _resolve_tables(preset_out_bias, cache(load_preset_out_bias_table))
    return canonical_bias(resolved, type_map)
