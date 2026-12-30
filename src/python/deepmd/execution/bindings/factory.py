# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construct live PyTorch models from input definitions and selected weights."""

import json
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.config.factory import (
    ModelFactory,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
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


def get_model(
    data: dict,
    *,
    reference_state: dict[str, Any] | None = None,
    prefix: str = "model.Default.",
) -> BaseModel:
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
    # A saved frozen task can itself refer to another checkpoint. Only the
    # outermost state owns the current weights and the shapes of its splines.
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
                else read_archive(path).model_record()
            )
            model = deserialize_export_model(record)
            data = record.get("model_def_script") or {}
            break
        selected = select_checkpoint_head(load_model_state(path), require_head=True)
        if reference_state is None:
            weights = reference_state = selected.state
            prefix = "model.Default."
        data = selected.params
    else:
        definition = (
            _with_pair_tables(data, reference_state, prefix)
            if reference_state is not None
            else data
        )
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


def _with_pair_tables(data: dict, state: dict[str, Any], prefix: str) -> dict:
    """Supply the recorded spline grids before allocating the task's buffers.

    Switching potentials use the second term. Additive potentials keep
    the order and element maps declared by the composition.
    """

    def table(index: int) -> tuple[np.ndarray, np.ndarray]:
        key = f"{prefix}atomic_model.models.{index}."
        info = state.get(key + "tab_info")
        values = state.get(key + "tab_data")
        if info is None or values is None:
            raise ValueError(
                f"Missing pair table at {key!r}. Expected tab_info and tab_data."
            )
        return to_numpy_array(info).copy(), to_numpy_array(values).copy()

    if "use_srtab" in data:
        return {**data, "use_srtab": table(1)}
    if "models" not in data:
        return data
    children = [
        {**child, "tab_file": table(index)} if child.get("type") == "pairtab" else child
        for index, child in enumerate(data["models"])
    ]
    return {**data, "models": children}
