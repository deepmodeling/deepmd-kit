# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export one head of a training checkpoint."""

import logging
from pathlib import (
    Path,
)

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.execution.bindings.factory import (
    restore_model_state,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.export import (
    serialization,
)
from deepmd.pretrained import (
    resolve_model_path,
)

log = logging.getLogger(__name__)


def export_checkpoint(
    model: str,
    output: str = "frozen_model",
    head: str | None = None,
    lower_kind: str = "auto",
    *,
    with_comm: bool = True,
    compress: bool = False,
) -> list[str]:
    """Freeze a checkpoint and return the method citation keys of the selected head.

    Parameters
    ----------
    model
        Training checkpoint or directory containing ``model.ckpt.pt``.
    output
        Destination path. Without an explicit suffix, bounded neighborhoods
        select ``.pte`` and full neighborhoods select ``.pt2``.
    head
        Task to freeze. Required for a multi-task checkpoint.
    lower_kind
        ``"auto"`` and ``"graph"`` preserve the selected neighborhood. Automatic
        selection uses the compact layout for eligible compiled programs.
        ``"nlist"`` requests bounded neighbors where supported.
    with_comm
        Include a separate multi-rank program for models that require it.
    compress
        Tabulate the loaded model before exporting its inference program.
    """
    checkpoint = Path(model)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.ckpt.pt"
    else:
        checkpoint = Path(resolve_model_path(str(checkpoint), suffixes=(".pt",)))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint path '{checkpoint}' does not exist.")
    selected = select_checkpoint_head(
        load_model_state(str(checkpoint)), head, require_head=True
    )
    module = restore_model_state(selected.state).eval()
    if not output.endswith((".pte", ".pt2")):
        bounded = lower_kind == "nlist" or model_uses_bounded_neighbors(module)
        suffix = ".pte" if bounded else ".pt2"
        output = str(Path(output).with_suffix(suffix))

    if compress:
        from deepmd.export.compress import (
            compress_model,
        )

        return compress_model(
            module,
            output,
            model_def_script=selected.params,
            lower_kind=lower_kind,
            with_comm=with_comm,
        )

    keys = serialization.deserialize_to_file(
        output,
        serialize_model(module, selected.params),
        lower_kind=lower_kind,
        with_comm=with_comm,
    )
    log.info("Saved frozen model to %s", output)
    return keys
