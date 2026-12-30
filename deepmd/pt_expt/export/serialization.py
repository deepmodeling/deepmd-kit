# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable model records and entry points for PyTorch Export deployment."""

import json
import logging
from pathlib import (
    Path,
)

import torch

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.serialization import (
    bounded_neighbors,
    model_to_array_records,
    read_saved_min_nbor_dist,
)
from deepmd.pt_expt.export.archive import (
    decode_model_record,
    deserialize_export_weights,
    pt2_package_path,
    read_archive,
    restore_neighborhood,
    write_pt2_entries,
)
from deepmd.utils.citation import (
    model_citation_keys,
)

log = logging.getLogger(__name__)


def serialize_model(model: torch.nn.Module, model_def_script: dict | None) -> dict:
    """Snapshot the selected model, its construction parameters and neighbor statistic."""
    from deepmd.pt_expt.model.graph_lower import (
        model_supports_embedding,
    )

    record = {
        "model": model.serialize(),
        "model_def_script": model_def_script,
        "lower_input_kind": "graph",
        "bounded_neighbors": model_uses_bounded_neighbors(model),
        "supports_embedding": model_supports_embedding(model),
    }
    minimum = model.get_min_nbor_dist()
    if minimum is not None:
        record["min_nbor_dist"] = float(minimum)
    return record


def bind_eager_state(model: torch.nn.Module, record: dict) -> None:
    """Restore the selected neighborhood and distance statistic on a live model."""
    restore_neighborhood(model, bounded_neighbors(record))
    minimum, _ = read_saved_min_nbor_dist(model, record)
    if minimum is not None:
        model.min_nbor_dist = minimum


def deserialize_model(record: dict) -> torch.nn.Module:
    """Restore the selected branch's weights, neighborhood and distance statistic."""
    model = deserialize_export_weights(record)
    bind_eager_state(model, record)
    return model


def serialize_from_file(model_file: str) -> dict:
    """Read portable weights from a training checkpoint or deployment archive.

    A checkpoint supplies the live model's neighborhood semantics. An exported
    program records its concrete lower ABI and atomic virial support in metadata.
    """
    if model_file.endswith(".pt"):
        from deepmd.pt_expt.checkpoint import (
            load_model_state,
        )
        from deepmd.pt_expt.model.checkpoint import (
            restore_checkpoint,
        )

        selected = restore_checkpoint(load_model_state(model_file), require_head=True)
        return serialize_model(selected.model.eval(), selected.params)
    if not model_file.endswith((".pt2", ".pte")):
        raise ValueError(f"Expected a .pt, .pt2 or .pte model, got {model_file!r}.")
    records = read_archive(model_file)
    model = decode_model_record(records.model_json, records.metadata)
    model.pop("training", None)
    model["do_atomic_virial"] = records.metadata["do_atomic_virial"]
    if records.model_def_script is not None:
        model["model_def_script"] = records.model_def_script
    return model


def _archive_extra_files(
    data: dict, metadata: dict
) -> tuple[dict[str, str], list[str]]:
    """Encode the portable snapshot and return the method keys stored alongside it."""
    # Runtime programs, construction parameters and weights have independent
    # entries. Only model variables and the measured distance belong in model.json.
    snapshot = {"model": data["model"]}
    minimum, _ = read_saved_min_nbor_dist(None, data)
    if minimum is not None:
        snapshot["min_nbor_dist"] = minimum
    if (biases := (data.get("@variables") or {}).get("unfolded_bias")) is not None:
        snapshot["@variables"] = {"unfolded_bias": biases}
    # Feature evaluation must use the same embedding as the traced program
    # when the archive stores tables solely for conversion.
    if data.get("auxiliary_tables"):
        metadata = {**metadata, "auxiliary_tables": True}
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
    do_atomic_virial: bool = True,
    lower_kind: str | None = None,
    *,
    with_comm: bool = True,
) -> list[str]:
    """Deserialize a dictionary to a .pte or .pt2 model file.

    Builds a PyTorch model from the dict, traces it via make_fx,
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
    do_atomic_virial : bool
        Include per-atom virial corrections by default. Only bounded
        neighborhoods support export without these corrections.
    lower_kind : str or None
        ``"auto"`` preserves the recorded neighborhood and selects the compact
        graph layout for eligible ``.pt2`` models. ``"graph"`` selects the
        ordinary graph layout. ``"nlist"`` requests a graph with bounded
        neighbors on models that support selection.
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

    snapshot = resolve_export(model_file, data, lower_kind)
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
            do_atomic_virial=do_atomic_virial
            or not model_uses_bounded_neighbors(snapshot.model),
            with_comm=with_comm,
        )
        lower = trace_lower(prepared)
        with pt2_package_path(model_file) as path:
            programs = (
                compile_programs(Path(path), prepared, lower) if snapshot.aoti else {}
            )
            records, keys = _archive_extra_files(data, lower.metadata)
            if snapshot.aoti:
                write_pt2_entries(path, records, programs)
            else:
                torch.export.save(lower.program, path, extra_files=records)
    return keys
