# SPDX-License-Identifier: LGPL-3.0-or-later
"""Load output bias and pair potential tables."""

import json
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

BUNDLED_TABLES_FILE = (
    Path(__file__).parents[1] / "dpmodel/elements/preset_out_bias_tables.json"
)


def bundled_preset_out_bias_tables() -> dict[str, dict[str, Any]]:
    """Load the bundled isolated-atom reference energies in eV.

    Returns
    -------
    dict[str, dict[str, Any]]
        Tables keyed by name. Each table maps element symbols to energies
        or records with a value and reference state.
    """
    with BUNDLED_TABLES_FILE.open(encoding="utf-8") as stream:
        database = json.load(stream)
    return {name: entry["values"] for name, entry in database.items()}


def load_preset_out_bias_table(
    spec: str, *, files: set[str] | None = None, base: Path = Path(".")
) -> dict[str, Any]:
    """Look up a preset table by its bundled name or read it from a JSON file.

    Parameters
    ----------
    spec
        The name of a bundled table, or the path of a JSON file keyed by
        element name, relative to the given base directory or absolute. A
        bundled name takes precedence.
    files
        Record the table's source file for output conflict checks.
    base
        Directory for relative file references after bundled name lookup.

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
        if files is not None:
            files.add(str(BUNDLED_TABLES_FILE))
        return tables[spec]
    path = base / spec
    if not path.is_file():
        raise ValueError(
            f"Unknown preset_out_bias table {spec!r}. Use a bundled table from "
            f"{sorted(tables)} or a path to a JSON file."
        )
    with path.open(encoding="utf-8") as stream:
        table = json.load(stream)
    if files is not None:
        files.add(str(path.absolute()))
    if not isinstance(table, dict):
        raise ValueError(
            f"The preset_out_bias table {spec!r} must be a JSON object keyed by "
            f"element name, got {type(table).__name__}. "
            'For example, {"H": -1.1}.'
        )
    return table


def load_pair_table(filename: str, dtype: type[np.floating]) -> np.ndarray:
    """Read raw distances and pair energies as a two-dimensional array."""
    return np.loadtxt(filename, dtype=dtype, ndmin=2)
