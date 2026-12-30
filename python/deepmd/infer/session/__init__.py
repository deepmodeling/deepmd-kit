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

from deepmd.pretrained.registry import (
    is_portable_model,
    resolve_model_path,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.spin_model import (
        SpinModel,
    )
    from deepmd.infer.session.base import (
        ModelEvaluator,
    )

    ModelInput = (
        str | PathLike[str] | BaseModel | SpinModel | torch.nn.Module | dict[str, Any]
    )


def open_session(model: ModelInput, **options: Any) -> ModelEvaluator:
    """Resolve a model name or path and load only the required execution engine."""
    if isinstance(model, (str, PathLike)):
        model = resolve_model_path(fspath(model))
    if _is_numpy_model(model):
        from deepmd.infer.session.reference import (
            ReferenceSession,
        )

        return ReferenceSession(model, **options)

    from deepmd.infer.session.torch import (
        InferenceSession,
    )

    return InferenceSession(model, **options)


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
    from deepmd.dpmodel.model.spin_model import (
        SpinModel,
    )

    if isinstance(source, (BaseModel, SpinModel)):
        return True
    raise TypeError(
        "Expected a model path, live model or serialized model record, "
        f"got {type(source).__name__}."
    )
