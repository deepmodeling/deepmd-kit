# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fold one task and its expert coefficients into a reusable checkpoint.

The merged model retains the original type map. Selected elements keep their
individual weight increments. Other elements use only the shared weights.
"""

import logging

import torch

log = logging.getLogger(__name__)


def moe_merge(
    input_file: str,
    output: str,
    elements: list[str] | None = None,
    charge_spin: list[float] | None = None,
    head: str | None = None,
) -> None:
    """
    Merge the experts of an MoE checkpoint for one scenario.

    Parameters
    ----------
    input_file
        Checkpoint of an MoE model.
    output
        Path of the merged checkpoint.
    elements
        Elements that keep weights of their own in the merged model, or
        ``["all"]`` for every element with them; None or empty merges into the
        plain model.
    charge_spin
        Frame charge and spin multiplicity; None takes the model default.
    head
        Branch name or alias of a multi-task checkpoint. The branch name
        identifies the task of the merged model.

    Raises
    ------
    ValueError
        If the checkpoint is not a training checkpoint, the branch of
        a multi-task checkpoint is not given or unknown, a branch is given for
        a single-task checkpoint, ``all`` is given next to other elements, or
        the model cannot be merged for the scenario.
    NotImplementedError
        If the model is not built from one top-level descriptor and fitting.
    """
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
    from deepmd.dpmodel.model.expert_merge import (
        merge_experts,
        merged_model_params,
    )
    from deepmd.dpmodel.nn.expert_route import (
        ALL_ELEMENTS,
        ExpertScenario,
    )
    from deepmd.export.serialization import (
        deserialize_model,
        serialize_model,
    )
    from deepmd.model.checkpoint import (
        restore_checkpoint,
    )
    from deepmd.model.records import (
        load_model_state,
    )
    from deepmd.model.state import (
        ModelState,
    )

    # === Step 1. Load the MoE model ===
    state_dict = load_model_state(input_file)
    extra_state = state_dict.get("_extra_state")
    if not isinstance(extra_state, dict) or not isinstance(
        extra_state.get("model_params"), dict
    ):
        raise ValueError(
            f"'{input_file}' is not a training checkpoint: its model state "
            "has no '_extra_state.model_params'"
        )
    branches = extra_state["model_params"].get("model_dict")
    if branches is None and head is not None:
        raise ValueError(
            f"--task selects a branch of a multi-task checkpoint; '{input_file}' "
            "is a single-task checkpoint"
        )
    selected = restore_checkpoint(state_dict, head, require_head=True)

    # === Step 2. Merge the experts on the array-API model ===
    elements = list(elements or [])
    if ALL_ELEMENTS in elements and len(elements) > 1:
        raise ValueError(
            f"`{ALL_ELEMENTS}` names every element with weights of its own and "
            f"stands alone; got {elements}"
        )
    scenario = ExpertScenario(
        charge_spin=charge_spin,
        elements=ALL_ELEMENTS if elements == [ALL_ELEMENTS] else tuple(elements),
    )
    record = serialize_model(selected.model, selected.params)
    merged = BaseModelDP.deserialize(record["model"])
    merge_experts(merged, scenario)

    # === Step 3. Build the merged model from its parameters ===
    params = merged_model_params(selected.params, merged)
    if selected.head is not None:
        params["task"] = selected.head
    record["model"] = merged.serialize()
    record["model_def_script"] = params
    result = deserialize_model(record)
    torch.save({"model": ModelState(result, model_params=params).state_dict()}, output)
    kept = "no element" if not elements else " ".join(elements)
    log.info("Saved the merged model to %s (weights of their own: %s)", output, kept)
