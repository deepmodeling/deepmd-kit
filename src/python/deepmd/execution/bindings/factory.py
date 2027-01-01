# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construct live PyTorch models from input definitions and selected weights."""

import json
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import torch

from deepmd.checkpoint.definition import (
    restore_definition,
)
from deepmd.config.branches import (
    DEFAULT_TASK_KEY,
    CheckpointHead,
)
from deepmd.config.factory import (
    ModelFactory,
    prepare_model_config,
)
from deepmd.dpmodel.serialization import (
    load_dp_model,
)
from deepmd.execution.bindings import (
    atomic_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.execution.bindings.records import (
    deserialize_export_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.execution.programs.archive import (
    read_archive,
)
from deepmd.pretrained import (
    is_portable_model,
    resolve_model_path,
)

_FACTORY = ModelFactory(BaseModel, atomic_model)


@torch.inference_mode(False)
def get_model(
    data: dict,
    *,
    reference_state: dict[str, Any] | None = None,
    prefix: str = f"model.{DEFAULT_TASK_KEY}.",
) -> BaseModel:
    """Construct one task, resolving its frozen references and tabulated terms.

    The parameters and buffers participate in local autograd for forces,
    even when the caller constructs and evaluates the model in inference mode.

    Parameters
    ----------
    data
        A single task definition.
    reference_state
        Checkpoint containing the task's spline grids and any recorded
        pair-embedding prior. These determine tensor shapes. On restart,
        the trainer restores task weights before binding shared parameters.
    prefix
        Task prefix in the checkpoint when the complete state is available.
    """
    # A saved frozen task can itself refer to another checkpoint. Only the
    # outermost state owns the weights and determines their shapes.
    references = set()
    weights = None
    while data.get("type") == "frozen":
        path = resolve_model_path(data["model_file"])
        source = Path(path).resolve()
        if source in references:
            raise ValueError(f"Circular frozen model reference to {path!r}.")
        references.add(source)
        if not path.endswith(".pt"):
            record = (
                load_dp_model(path)
                if is_portable_model(path)
                else read_archive(path).model_record(deployment=True)
            )
            model = deserialize_export_model(record)
            data = record.get("model_def_script") or {}
            break
        selected = select_checkpoint_head(load_model_state(path), require_head=True)
        if reference_state is None:
            weights = reference_state = selected.state
            prefix = f"model.{DEFAULT_TASK_KEY}."
        data = selected.params
    else:
        definition = prepare_model_config(
            data,
            fitting_base=BaseModel._fitting_base,
            recorded=reference_state is not None,
        )
        if reference_state is not None:
            definition = restore_definition(definition, reference_state, prefix)
        model = _FACTORY.get_model(definition)

    if weights is not None:
        ModelState(model).load_state_dict(weights)
    if references:
        model.model_def_script = json.dumps(data)
        model.eval().requires_grad_(False)
    return model


def restore_model_state(state: dict[str, Any]) -> BaseModel:
    """Bind the parameters and persistent buffers of one selected checkpoint."""
    model = get_model(state["_extra_state"]["model_params"], reference_state=state)
    ModelState(model).load_state_dict(state)
    return model


def restore_checkpoint_head(
    path: str, head: CheckpointHead = None, *, require_head: bool = False
) -> tuple[BaseModel, dict[str, Any], dict[str, Any]]:
    """Read one checkpoint branch and return the eval model, full script and params."""
    selected = select_checkpoint_head(
        load_model_state(path), head, require_head=require_head
    )
    return restore_model_state(selected.state).eval(), selected.script, selected.params
