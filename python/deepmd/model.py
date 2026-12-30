# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construct live PyTorch models from input definitions and selected weights."""

import json
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.pretrained.registry import (
    is_portable_model,
    resolve_model_path,
)

if TYPE_CHECKING:
    from deepmd.execution.bindings.models import (
        BaseModel,
    )


def get_model(
    data: dict,
    *,
    reference_state: dict[str, Any] | None = None,
    prefix: str = "model.Default.",
) -> "BaseModel":
    """Construct one task, resolving its frozen references and tabulated terms.

    Parameters
    ----------
    data
        A single task definition.
    reference_state
        Checkpoint containing the task's spline grids. During restart, the
        training loop restores all task weights after binding shared modules.
    prefix
        Task prefix in the checkpoint when the complete state is available.
    """
    from deepmd.execution.bindings.models import (
        build_model,
    )

    references = set()
    state = None
    while data.get("type") == "frozen":
        path = resolve_model_path(data["model_file"])
        if path in references:
            raise ValueError(f"Circular frozen model reference to {path!r}.")
        references.add(path)
        if not path.endswith(".pt"):
            model, data = _load_frozen_record(path)
            break
        selected = select_checkpoint_head(load_model_state(path), require_head=True)
        if reference_state is None:
            state = reference_state = selected.state
            prefix = "model.Default."
        data = selected.params
    else:
        model = build_model(data, reference_state, prefix)

    if state is not None:
        _load_weights(model, state)
    if references:
        model.model_def_script = json.dumps(data)
        model.eval().requires_grad_(False)
    return model


def restore_model_state(state: dict[str, Any]) -> "BaseModel":
    """Bind the parameters and persistent buffers of one selected checkpoint."""
    model = get_model(state["_extra_state"]["model_params"], reference_state=state)
    _load_weights(model, state)
    return model


def _load_weights(model: "BaseModel", state: dict[str, Any]) -> None:
    from deepmd.execution.bindings.state import (
        ModelState,
    )

    ModelState(model).load_state_dict(state)


def _load_frozen_record(path: str) -> tuple["BaseModel", dict]:
    """Restore one portable model or the weights embedded in a deployment."""
    from deepmd.export.archive import (
        deserialize_export_model,
        read_archive,
    )

    if is_portable_model(path):
        from deepmd.dpmodel.serialization import (
            serialize_from_file,
        )

        record = serialize_from_file(path)
    else:
        record = read_archive(path).model_record()
    return deserialize_export_model(record), record.get("model_def_script") or {}
