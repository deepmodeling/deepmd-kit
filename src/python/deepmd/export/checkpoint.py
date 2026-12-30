# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export one head of a training checkpoint."""

import logging
from pathlib import (
    Path,
)

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.export import (
    check_export_path,
    serialization,
    with_default_suffix,
)
from deepmd.files import (
    check_output_paths,
)
from deepmd.loggers import (
    log_destinations,
)
from deepmd.pretrained import (
    resolve_model_path,
)

log = logging.getLogger(__name__)


def _resolve_checkpoint(model: str) -> str:
    """Resolve a freeze input to one training checkpoint."""
    checkpoint = Path(model)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.ckpt.pt"
    else:
        checkpoint = Path(resolve_model_path(str(checkpoint), suffixes=(".pt",)))
    if checkpoint.suffix != ".pt":
        raise ValueError(f"Freezing requires a .pt checkpoint, got '{checkpoint}'.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint path '{checkpoint}' does not exist.")
    return str(checkpoint)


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
    checkpoint = _resolve_checkpoint(model)
    module, params = serialization.restore_export_head(checkpoint, head)
    bounded = lower_kind == "nlist" or model_uses_bounded_neighbors(module)
    output = with_default_suffix(output, ".pte" if bounded else ".pt2")
    check_export_path(output)
    check_output_paths([output, *log_destinations(1)], [checkpoint])

    if compress:
        from deepmd.export.compress import (
            compress_model,
        )

        return compress_model(
            module,
            output,
            model_def_script=params,
            lower_kind=lower_kind,
            with_comm=with_comm,
        )

    keys = serialization.deserialize_to_file(
        output,
        serialize_model(module, params),
        lower_kind=lower_kind,
        with_comm=with_comm,
    )
    log.info("Saved frozen model to %s", output)
    return keys
