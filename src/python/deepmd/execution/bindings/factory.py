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
import torch

from deepmd.components import (
    DPA4_TYPES,
)
from deepmd.config.branches import (
    DEFAULT_TASK_KEY,
    CheckpointHead,
)
from deepmd.config.factory import (
    ModelFactory,
    prepare_model_config,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.descriptor.type_tables import (
    TypeSelection,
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
            definition = _checkpoint_definition(definition, reference_state, prefix)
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


def checkpoint_descriptor(
    config: dict,
    state: dict[str, Any],
    key: str,
    type_maps: tuple[list[str], list[str]] | None = None,
) -> dict:
    """Restore the pair features that determine the first layer's input width.

    Each ordered pair includes the prior columns of both elements. For a
    fine-tuning target, select rows in target order and keep the padding row.
    """
    if config.get("type") == "hybrid":
        children = [
            checkpoint_descriptor(
                child, state, f"{key}descrpt_list.{index}.", type_maps
            )
            for index, child in enumerate(config["list"])
        ]
        return {**config, "list": children}
    prior = state.get(key + "pair_film.periodic_prior")
    if prior is None:
        return config
    table = to_numpy_array(prior)
    rows = table.copy() if type_maps is None else TypeSelection(*type_maps).rows(table)
    return {**config, "periodic_prior": rows}


def _checkpoint_definition(data: dict, state: dict[str, Any], prefix: str) -> dict:
    """Supply recorded arrays that determine the shapes of model components.

    The expanded composition and hybrid descriptor lists have the same
    order as their registered modules. A switching potential places the
    learned descriptor first and its spline grid second.
    """
    atomic = f"{prefix}atomic_model."

    def table(index: int) -> tuple[np.ndarray, np.ndarray]:
        key = f"{atomic}models.{index}."
        info = state.get(key + "tab_info")
        values = state.get(key + "tab_data")
        if info is None or values is None:
            raise ValueError(
                f"Missing pair table at {key!r}. Expected tab_info and tab_data."
            )
        return to_numpy_array(info), to_numpy_array(values)

    def term(config: dict, index: int | None = None) -> dict:
        if "descriptor" not in config:
            return config
        key = atomic if index is None else f"{atomic}models.{index}."
        # The DPA4 energy network stores its output projection separately
        # from its hidden layers. An implicit fitting must match that layout.
        fitting = config.get("fitting_net", {})
        if fitting.get("type") == "unimol_pretrain" or (
            fitting.get("type") == "polar" and not fitting.get("shift_diag", True)
        ):
            # These heads ignored assigned offsets in checkpoint inputs.
            config = {**config, "preset_out_bias": None}
        if (
            "type" not in fitting
            and config["descriptor"].get("type") in DPA4_TYPES
            and key + "fitting_net.nets._module_networks.0.output_layer.w" in state
        ):
            config = {**config, "fitting_net": {**fitting, "type": "dpa4_ener"}}
        return {
            **config,
            "descriptor": checkpoint_descriptor(
                config["descriptor"], state, key + "descriptor."
            ),
        }

    if "use_srtab" in data:
        # In pt_expt records without an effective reference, switching
        # omitted the preset on the learned term even when requested.
        references = state.get("_extra_state", {}).get("srtab_vacuum_ref", {})
        task = prefix.removeprefix("model.").removesuffix(".")
        learned = term(data, 0)
        fitting = {
            **learned.get("fitting_net", {}),
            "vacuum_ref": references.get(task, False),
        }
        return {**learned, "use_srtab": table(1), "fitting_net": fitting}
    if "models" not in data:
        return term(data)
    children = [
        {**child, "tab_file": table(index)}
        if child.get("type") == "pairtab"
        else term(child, index)
        for index, child in enumerate(data["models"])
    ]
    return {**data, "models": children}
