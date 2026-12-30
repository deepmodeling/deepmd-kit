# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export one head of a training checkpoint."""

import logging
from pathlib import (
    Path,
)

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.pt_expt.checkpoint import (
    load_model_state,
)
from deepmd.pt_expt.export import (
    serialization,
)
from deepmd.pt_expt.export.compress import (
    compress_model,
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
        load_model_state(str(checkpoint)), head, require_head=True
    )
    m = selected.model.eval()
    if not output.endswith((".pte", ".pt2")):
        bounded = lower_kind == "nlist" or model_uses_bounded_neighbors(m)
        suffix = ".pte" if bounded else ".pt2"
        output = str(Path(output).with_suffix(suffix))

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
        lower_kind=lower_kind,
        with_comm=with_comm,
    )
    log.info("Saved frozen model to %s", output)
    return keys
