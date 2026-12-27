# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export one head of a PT-expt training checkpoint."""

import logging
from pathlib import (
    Path,
)

from deepmd.pt_expt.checkpoint import (
    CheckpointPath,
)
from deepmd.pt_expt.export import (
    serialization,
)
from deepmd.pt_expt.export.compress import (
    compress_model,
)
from deepmd.pt_expt.export.snapshot import (
    deployment_lower,
)
from deepmd.pt_expt.model.checkpoint import (
    restore_checkpoint,
)

log = logging.getLogger(__name__)


def export_checkpoint(
    model: str,
    output: str,
    *,
    head: str | None,
    lower_kind: str,
    with_comm: bool,
    compress: bool,
) -> list[str]:
    """Export the selected head and return the artifact's method citation keys."""
    checkpoint = Path(model)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.ckpt.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint path '{checkpoint}' does not exist.")
    selected = restore_checkpoint(
        CheckpointPath.load(str(checkpoint)), head, require_head=True
    )
    m = selected.model.eval()
    form = deployment_lower(m, lower_kind, prefer_graph=True)
    if not output.endswith((".pte", ".pt2")):
        suffix = ".pt2" if form == "graph" else ".pte"
        output = str(Path(output).with_suffix(suffix))
    # The portable record omits the checkpoint's graph opt-out. Only a
    # selected graph may specialize its ABI on the final AOTI snapshot.
    if lower_kind == "auto" and (form == "nlist" or not output.endswith(".pt2")):
        lower_kind = form

    if compress:
        return compress_model(
            m,
            output,
            model_def_script=selected.params,
            lower_kind=lower_kind,
            with_comm=with_comm,
        )

    keys = serialization.deserialize_to_file(
        output,
        serialization.serialize_model(m, selected.params),
        do_atomic_virial=form == "graph",
        lower_kind=lower_kind,
        with_comm=with_comm,
    )
    log.info("Saved frozen model to %s", output)
    return keys
