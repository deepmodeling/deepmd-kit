# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export one head of a training checkpoint."""

import logging
from pathlib import (
    Path,
)

from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.export import (
    resolve_export_path,
    serialization,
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


def _resolve_checkpoint(model: str | Path) -> str:
    """Resolve a freeze input to one training checkpoint."""
    checkpoint = Path(model)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.ckpt.pt"
    else:
        checkpoint = Path(resolve_model_path(model, suffixes=(".pt",)))
    if checkpoint.suffix != ".pt":
        raise ValueError(f"Freezing requires a .pt checkpoint, got '{checkpoint}'.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint path '{checkpoint}' does not exist.")
    return str(checkpoint)


def export_checkpoint(
    model: str | Path,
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
        Destination path. Bare and numbered prefixes select ``.pt2``.
        Specify ``.pte`` for a Python-only PyTorch export.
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
    output = resolve_export_path(output)
    check_output_paths([output, *log_destinations()], [checkpoint])
    from deepmd.export.snapshot import (
        resolve_lower_request,
    )

    layout, force_bounded = resolve_lower_request(lower_kind)
    module, params = serialization.restore_export_head(checkpoint, head)
    if force_bounded:
        module.restore_neighborhood(bounded=True)

    if compress:
        from deepmd.export.compress import (
            compress_model,
        )

        return compress_model(
            module,
            output,
            model_def_script=params,
            lower_kind=layout,
            with_comm=with_comm,
        )

    record = serialize_model(module, params)
    del module
    keys = serialization.export_model_record(
        output, record, lower_kind=layout, with_comm=with_comm
    )
    log.info("Saved frozen model to %s", output)
    return keys
