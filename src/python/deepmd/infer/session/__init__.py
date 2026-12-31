# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select a model source and open a session for the chosen head."""

from __future__ import (
    annotations,
)

import sys
from os import (
    PathLike,
    fspath,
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
    is_portable_model,
    resolve_model_path,
)

if TYPE_CHECKING:
    import ase.neighborlist
    import torch

    from deepmd.config.branches import (
        CheckpointHead,
    )
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.evaluation.budget import (
        AutoBatchSize,
    )
    from deepmd.infer.session.base import (
        ModelEvaluator,
    )

    ModelInput = str | PathLike[str] | BaseModel | torch.nn.Module | dict[str, Any]


def open_session(
    model: ModelInput,
    *,
    head: CheckpointHead = None,
    auto_batch_size: bool | int | AutoBatchSize = True,
    neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None = None,
    **torch_options: Any,
) -> ModelEvaluator:
    """Resolve a model name or path and load only the required execution engine."""
    if isinstance(model, (str, PathLike)):
        model = resolve_model_path(fspath(model))
        if logs := log_destinations():
            check_output_paths(logs, [model])
    if _is_numpy_model(model):
        from deepmd.infer.session.reference import (
            ReferenceSession,
        )

        return ReferenceSession(
            model,
            head=head,
            auto_batch_size=auto_batch_size,
            neighbor_list=neighbor_list,
        )

    from deepmd.infer.session.torch import (
        InferenceSession,
    )

    return InferenceSession(
        model,
        head=head,
        auto_batch_size=auto_batch_size,
        neighbor_list=neighbor_list,
        **torch_options,
    )


def _is_numpy_model(source: ModelInput) -> bool:
    """Identify NumPy models without importing Torch for reference evaluation."""
    if isinstance(source, str):
        return is_portable_model(source)
    if isinstance(source, dict):
        return False

    # Torch modules can inherit from the NumPy model class. A live module
    # necessarily has Torch loaded, even when the caller imports it indirectly.
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(source, torch.nn.Module):
        return False

    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )

    if isinstance(source, BaseModel):
        return True
    raise TypeError(
        "Expected a model path, live model or serialized model record, "
        f"got {type(source).__name__}."
    )
