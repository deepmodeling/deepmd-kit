# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select a model source and open a session for the chosen head."""

from __future__ import (
    annotations,
)

from os import (
    PathLike,
)
from typing import (
    TYPE_CHECKING,
    Any,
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

if TYPE_CHECKING:
    import ase.neighborlist
    import torch

    from deepmd.batch_size import (
        AutoBatchSize,
    )
    from deepmd.infer.session.base import (
        ModelEvaluator,
    )
    from deepmd.options import (
        CheckpointHead,
    )

    ModelInput = str | PathLike[str] | torch.nn.Module | dict[str, Any]


def open_session(
    model: ModelInput,
    *,
    head: CheckpointHead = None,
    auto_batch_size: bool | int | AutoBatchSize = True,
    neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None = None,
    device: str | torch.device | None = None,
    nlist_backend: str = "auto",
    neighbor_graph_method: str = "auto",
    neighbor_skin: float = 0.0,
) -> ModelEvaluator:
    """Bind a checkpoint, deployment program or in-memory model for prediction."""
    if isinstance(model, (str, PathLike)):
        model = resolve_model_path(model)
        if logs := log_destinations():
            check_output_paths(logs, [model])

    from deepmd.infer.session.torch import (
        InferenceSession,
    )

    return InferenceSession(
        model,
        head=head,
        auto_batch_size=auto_batch_size,
        neighbor_list=neighbor_list,
        device=device,
        nlist_backend=nlist_backend,
        neighbor_graph_method=neighbor_graph_method,
        neighbor_skin=neighbor_skin,
    )
