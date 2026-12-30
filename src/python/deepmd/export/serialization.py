# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable model records and entry points for PyTorch Export deployment."""

from __future__ import (
    annotations,
)

import logging
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.serialization import (
    staged_model_path,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.programs.archive import (
    archive_extra_files,
    read_archive,
    write_pt2_entries,
)
from deepmd.export import (
    check_export_path,
)
from deepmd.pretrained import (
    resolve_model_path,
)

if TYPE_CHECKING:
    from deepmd.execution.bindings.models import (
        BaseModel,
    )

log = logging.getLogger(__name__)


def restore_export_head(
    path: str, head: str | None = None
) -> tuple[BaseModel, dict[str, Any]]:
    """Restore a single task and its configuration from a resolved checkpoint path."""
    from deepmd.execution.bindings.factory import (
        restore_model_state,
    )
    from deepmd.execution.checkpoint import (
        load_model_state,
        select_checkpoint_head,
    )

    selected = select_checkpoint_head(load_model_state(path), head, require_head=True)
    return restore_model_state(selected.state).eval(), selected.params


def serialize_from_file(model_file: str) -> dict:
    """Read portable source weights from a training checkpoint or deployment archive.

    A checkpoint supplies the live model's neighborhood semantics. An archive
    returns its stored source model record alongside the program's lower ABI,
    neighborhood and atomic virial flags, without replacing source reciprocal
    evaluation settings with deployment-only mesh overrides.
    """
    model_file = resolve_model_path(model_file, suffixes=(".pt", ".pt2", ".pte"))
    if model_file.endswith(".pt"):
        model, params = restore_export_head(model_file)
        return serialize_model(model, params)
    return read_archive(model_file).model_record()


def deserialize_to_file(
    model_file: str,
    data: dict,
    do_atomic_virial: bool = True,
    lower_kind: str | None = None,
    *,
    with_comm: bool = True,
) -> list[str]:
    """Export a portable model record as a dynamic program or a compiled package.

    Parameters
    ----------
    model_file : str
        The model file to be saved (.pte or .pt2).
    data : dict
        A portable record with weights in ``model``. Include ``model_def_script``
        to retain the selected training configuration for fine-tuning.
    do_atomic_virial : bool
        Include per-atom virial corrections by default. Only bounded
        neighborhoods support export without these corrections.
    lower_kind : str or None
        ``"auto"`` preserves the recorded neighborhood and selects the compact
        graph layout for eligible ``.pt2`` models. ``"graph"`` selects the
        ordinary graph layout. ``"nlist"`` requests a graph with bounded
        neighbors on models that support selection.
    with_comm : bool, optional
        Include a separate MPI program in ``.pt2`` packages when required.
        Set False to omit it for single-rank inference. Communication in
        the main program is unchanged.

    Returns
    -------
    list[str]
        Ordered method citation keys embedded in the exported artifact.
    """
    check_export_path(model_file)
    if "model_dict" in data["model"]:
        raise ValueError(
            "Export requires a single model. Use freeze --task to select a branch."
        )

    import torch

    from deepmd.dpmodel.model.base_model import (
        model_uses_bounded_neighbors,
    )
    from deepmd.export.package import (
        compile_programs,
    )
    from deepmd.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.export.tracing import (
        trace_lower,
    )

    snapshot = resolve_export(model_file, data, lower_kind)
    log.info(
        "Exporting %s with descriptors %s and graph layout %s.",
        model_file,
        ", ".join(snapshot.descriptors) or "none",
        snapshot.lower_kind,
    )
    with snapshot.kernel_policy():
        prepared = prepare_model(
            snapshot,
            do_atomic_virial=do_atomic_virial
            or not model_uses_bounded_neighbors(snapshot.model),
            with_comm=with_comm,
        )
        lower = trace_lower(prepared)
        # PyTorch derives its ZIP root from the staged filename. The primary
        # program and all supplemental entries must share the same root.
        with staged_model_path(model_file, filename="model.pt2") as path:
            programs = (
                compile_programs(Path(path), prepared, lower) if snapshot.aoti else {}
            )
            records, keys = archive_extra_files(data, lower.metadata)
            if snapshot.aoti:
                write_pt2_entries(path, records, programs)
            else:
                torch.export.save(lower.program, path, extra_files=records)
    return keys
