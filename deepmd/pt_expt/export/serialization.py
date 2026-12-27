# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable model records and entry points for PyTorch Export deployment."""

import json
import logging
from pathlib import (
    Path,
)

import torch

from deepmd.dpmodel.serialization import (
    model_to_array_records,
)
from deepmd.pt_expt.export.archive import (
    decode_model_record,
    deserialize_export_model,
    pt2_package_path,
    read_archive,
    write_pt2_entries,
)
from deepmd.utils.citation import (
    model_citation_keys,
)

log = logging.getLogger(__name__)


def read_saved_min_nbor_dist(
    model: torch.nn.Module, model_dict: dict
) -> tuple[float | None, str]:
    """Read a measured neighbor distance from the model or portable record.

    The model buffer takes precedence. PT-expt stores a top-level scalar
    and other backends can supply it among the portable variables.

    Returns
    -------
    float or None
        The stored minimal neighbor distance, None if the model has none.
    str
        Human-readable description of where the value was read from.
    """
    min_nbor_dist = model.get_min_nbor_dist()
    if min_nbor_dist is not None:
        return float(min_nbor_dist), "the model"
    min_nbor_dist = model_dict.get("min_nbor_dist")
    if min_nbor_dist is not None:
        return float(min_nbor_dist), "the model file"
    min_nbor_dist = (model_dict.get("@variables") or {}).get("min_nbor_dist")
    if min_nbor_dist is not None:
        return float(min_nbor_dist), "the model file (@variables)"
    return None, ""


def serialize_model(model: torch.nn.Module, model_def_script: dict | None) -> dict:
    """Snapshot the selected model, its construction parameters and neighbor statistic."""
    from deepmd.pt_expt.model.graph_lower import (
        model_uses_graph_lower,
    )

    graph = model.atomic_model.requires_full_neighbor_list() or model_uses_graph_lower(
        model
    )
    record = {
        "model": model.serialize(),
        "model_def_script": model_def_script,
        "lower_input_kind": "graph" if graph else "nlist",
    }
    minimum = model.get_min_nbor_dist()
    if minimum is not None:
        record["min_nbor_dist"] = float(minimum)
    return record


def deserialize_model(record: dict) -> torch.nn.Module:
    """Restore an inference model with the selected branch's neighbor statistic."""
    model = deserialize_export_model(record["model"])
    minimum, _ = read_saved_min_nbor_dist(model, record)
    if minimum is not None:
        model.min_nbor_dist = minimum
    return model


def serialize_from_file(model_file: str) -> dict:
    """Read portable weights from a training checkpoint or deployment archive.

    A checkpoint supplies the live model's neighborhood semantics. An exported
    program records its concrete lower ABI and atomic virial support in metadata.
    """
    if model_file.endswith(".pt"):
        from deepmd.pt_expt.checkpoint import (
            CheckpointPath,
        )
        from deepmd.pt_expt.model.checkpoint import (
            restore_checkpoint,
        )

        selected = restore_checkpoint(
            CheckpointPath.load(model_file), require_head=True
        )
        return serialize_model(selected.model.eval(), selected.params)
    if not model_file.endswith((".pt2", ".pte")):
        raise ValueError(f"Expected a .pt, .pt2 or .pte model, got {model_file!r}.")
    records = read_archive(model_file)
    model = decode_model_record(records.model_json)
    model.pop("training", None)
    # A portable record can carry its source ABI. The program's own
    # metadata describes the lower materialized for this backend.
    model["lower_input_kind"] = records.metadata.get(
        "lower_input_kind", model.get("lower_input_kind", "nlist")
    )
    model["do_atomic_virial"] = bool(records.metadata.get("do_atomic_virial", False))
    if records.model_def_script is not None:
        model["model_def_script"] = records.model_def_script
    return model


def _archive_extra_files(
    data: dict, override: dict | None, metadata: dict
) -> tuple[dict[str, str], list[str]]:
    """Encode the portable snapshot and return the method keys stored alongside it."""
    # Runtime programs, construction parameters and weights have independent
    # entries. Only model variables and the measured distance belong in model.json.
    source = data if override is None else {**data, **override}
    snapshot = {"model": source["model"]}
    if (minimum := source.get("min_nbor_dist")) is not None:
        snapshot["min_nbor_dist"] = float(minimum)
    elif (minimum := (source.get("@variables") or {}).get("min_nbor_dist")) is not None:
        snapshot["@variables"] = {"min_nbor_dist": float(minimum)}
    keys = model_citation_keys(snapshot["model"])
    files = {
        "metadata.json": json.dumps({**metadata, "citation_keys": keys}),
        "model_def_script.json": json.dumps(data.get("model_def_script") or {}),
        "model.json": json.dumps(
            model_to_array_records(snapshot), separators=(",", ":")
        ),
    }
    return files, keys


def deserialize_to_file(
    model_file: str,
    data: dict,
    model_json_override: dict | None = None,
    do_atomic_virial: bool = False,
    lower_kind: str | None = None,
    *,
    with_comm: bool = True,
) -> list[str]:
    """Deserialize a dictionary to a .pte or .pt2 model file.

    Builds a pt_expt model from the dict, traces it via make_fx,
    exports with dynamic shapes, and saves.

    Parameters
    ----------
    model_file : str
        The model file to be saved (.pte or .pt2).
    data : dict
        The dictionary to be deserialized (same format as dpmodel's
        serialize output, with "model" and optionally "model_def_script" keys).
        If ``data["model_def_script"]`` is present, it is embedded in the
        output so that ``--use-pretrain-script`` can extract descriptor/fitting
        params at finetune time.
    model_json_override : dict or None
        If provided, these weights replace the trace weights in model.json.
        Used by ``dp compress`` to store the compressed model dict while
        tracing the uncompressed model (make_fx cannot trace custom ops).
    do_atomic_virial : bool
        If True, export with per-atom virial correction (3 extra backward
        passes, ~2.5x slower).  Default False for best performance. Forced True
        for a graph lower, whose LAMMPS Kokkos consumer always reads it.
    lower_kind : str or None
        Which lower-forward schema the compiled AOTI graph consumes:
        The default uses a graph for full neighborhoods and a dense list otherwise.
        ``"nlist"`` traces the dense quartet
        (``extended_coord``/``extended_atype``/``nlist``/``mapping``);
        ``"graph"`` traces the NeighborGraph schema
        (``atype``/``n_node``/``edge_index``/``edge_vec``/``edge_mask`` and
        the destination/source CSR views) with a dynamic edge axis ``E`` that
        holds at least two storage slots, including guards.
        ``"auto"`` resolves to ``"graph"``, or to the compact canonical schema
        of an eligible model, for an exportable graph-lower ``.pt2`` and to
        ``"nlist"`` otherwise when the model permits neighbor selection.
        Backend conversion passes the source artifact's concrete lower kind;
        compatible source ABIs are mapped to the target's native schema while
        preserving their execution semantics. A graph lower preserves the
        selected inference operators and always includes the per-atom virial.
        The selected schema is recorded as ``lower_input_kind`` in
        ``metadata.json``.
    with_comm : bool, optional
        Include a communication artifact in ``.pt2`` exports for models with
        cross-rank message passing, by default True. Disable for
        single-process inference.

    Returns
    -------
    list[str]
        Ordered method citation keys embedded in the exported artifact.
    """
    if not model_file.endswith((".pt2", ".pte")):
        raise ValueError(f"Expected a .pt2 or .pte export path, got {model_file!r}.")
    if "model_dict" in data["model"]:
        raise ValueError(
            "Export requires a single model. Use freeze --task to select a branch."
        )

    from deepmd.pt_expt.export.package import (
        compile_programs,
    )
    from deepmd.pt_expt.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.pt_expt.export.tracing import (
        trace_lower,
    )

    snapshot = resolve_export(
        model_file, data, lower_kind, override=model_json_override
    )
    log.info(
        "Preparing model export to %s (descriptor=%s, lower=%s)...",
        model_file,
        ", ".join(snapshot.descriptors) or "none",
        snapshot.lower_kind,
    )
    log.debug("Exporting %s with the %s lower", model_file, snapshot.lower_kind)
    with snapshot.kernel_policy():
        prepared = prepare_model(
            snapshot,
            do_atomic_virial=do_atomic_virial or snapshot.graph,
            with_comm=with_comm,
        )
        lower = trace_lower(prepared)
        with pt2_package_path(model_file) as path:
            programs = (
                compile_programs(Path(path), prepared, lower) if snapshot.aoti else {}
            )
            records, keys = _archive_extra_files(
                data, model_json_override, lower.metadata
            )
            if snapshot.aoti:
                write_pt2_entries(path, records, programs)
            else:
                torch.export.save(lower.program, path, extra_files=records)
    return keys
