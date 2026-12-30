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
    partial,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

from deepmd.dpmodel.elements.output_bias import (
    CanonicalBias,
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


def load_preset_out_bias_table(
    spec: str, *, files: set[str] | None = None
) -> dict[str, Any]:
    """Look up a preset table by its bundled name or read it from a JSON file.

    Parameters
    ----------
    spec
        The name of a bundled table, or the path of a JSON file keyed by
        element name, relative to the working directory or absolute. A
        bundled name takes precedence.
    files
        Record the table's source file for output conflict checks.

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
    if not Path(spec).is_file():
        raise ValueError(
            f"Unknown preset_out_bias table {spec!r}. Use a bundled table from "
            f"{sorted(tables)} or a path to a JSON file."
        )
    with open(spec) as stream:
        table = json.load(stream)
    if files is not None:
        files.add(str(Path(spec).absolute()))
    if not isinstance(table, dict):
        raise ValueError(
            f"The preset_out_bias table {spec!r} must be a JSON object keyed by "
            f"element name, got {type(table).__name__}. "
            'For example, {"H": -1.1}.'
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


def _restart_table(
    reference: dict[str, Any],
    preset: dict[str, Any] | None,
    types: list[str] | None,
) -> dict[str, Any]:
    """Retain recorded values and check inline overrides in model order."""
    if preset and types:
        # A canonical table stores charge and spin conditions separately
        # from its energy column. A path refers to the entire saved table.
        overrides = {
            key: spec
            for key, spec in preset.items()
            if not isinstance(spec, str) or key not in reference
        }
        if overrides and canonical_bias(reference | overrides, types) != canonical_bias(
            reference, types
        ):
            raise ValueError(
                "Restart preset_out_bias differs from the checkpoint's "
                "isolated-atom reference values or conditions."
            )
    return deepcopy(reference)


def resolve_preset_out_bias_tables(
    model_config: dict[str, Any],
    *,
    recorded: dict[str, Any] | None = None,
    files: set[str] | None = None,
) -> dict[str, Any]:
    """Embed named or file-based tables throughout one model configuration.

    Each distinct table is read once. Task branches and composition terms
    own independent copies. A string naming a shared preset is resolved by
    multi-task preprocessing, outside the output table itself. Restart uses
    the recorded values and isolated-atom conditions even if an external
    table has changed. Explicit entries must describe the same reference.
    """
    read = cache(partial(load_preset_out_bias_table, files=files))

    def resolve(
        model: dict[str, Any], saved: dict[str, Any], types: list[str] | None = None
    ) -> dict[str, Any]:
        types = model.get("type_map", saved.get("type_map", types))
        preset = model.get("preset_out_bias")
        reference = saved.get("preset_out_bias")
        if isinstance(reference, dict) and not any(
            isinstance(value, str) for value in reference.values()
        ):
            model = {
                **model,
                "preset_out_bias": _restart_table(reference, preset, types),
            }
        elif isinstance(preset, dict):
            model = {**model, "preset_out_bias": _resolve_tables(preset, read)}
        if "model_dict" in model:
            tasks = saved.get("model_dict", {})
            branches = {
                key: resolve(task, tasks.get(key, {}), types)
                for key, task in model["model_dict"].items()
            }
            model = {**model, "model_dict": branches}
        if "models" in model:
            terms = saved.get("models", ())
            models = [
                resolve(term, terms[i] if i < len(terms) else {}, types)
                for i, term in enumerate(model["models"])
            ]
            model = {**model, "models": models}
        return model

    return resolve(model_config, recorded or {})


def normalize_preset_out_bias(
    preset_out_bias: dict[str, Any] | None,
    type_map: list[str],
) -> CanonicalBias | None:
    """Resolve external table names and project their entries into model order."""
    if preset_out_bias is None:
        return None
    resolved = _resolve_tables(preset_out_bias, cache(load_preset_out_bias_table))
    return canonical_bias(resolved, type_map)
