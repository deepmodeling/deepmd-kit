# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fold one task and its expert coefficients into a reusable checkpoint.

The merged model retains the original type map. Selected elements keep their
individual weight increments. Other elements use only the shared weights.
"""

import logging

from deepmd.dpmodel.serialization import (
    staged_model_path,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.train.progress.storage import (
    check_checkpoint_output,
)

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
        Elements retaining individual weight increments. Use ``["all"]`` to
        keep every available increment. None or an empty list keeps none.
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
    from deepmd.execution.bindings.factory import (
        restore_model_state,
    )
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
        serialize_model,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.execution.checkpoint import (
        load_model_state,
        select_checkpoint_head,
    )
    from deepmd.pretrained import (
        resolve_model_path,
    )

    # === Step 1. Load the MoE model ===
    source = resolve_model_path(input_file, suffixes=(".pt",))
    if not source.endswith(".pt"):
        raise ValueError(
            f"Expected a .pt checkpoint for expert merging, got {source!r}."
        )
    check_checkpoint_output(source, output)
    selected = select_checkpoint_head(load_model_state(source), head, require_head=True)
    if selected.head is None and head is not None:
        raise ValueError(
            f"--task selects a branch of a multi-task checkpoint. "
            f"'{input_file}' is a single-task checkpoint."
        )

    # === Step 2. Merge the experts on the array-API model ===
    elements = list(elements or [])
    if ALL_ELEMENTS in elements and len(elements) > 1:
        raise ValueError(
            f"Use '--elements {ALL_ELEMENTS}' alone or list individual elements."
        )
    scenario = ExpertScenario(
        charge_spin=charge_spin,
        elements=ALL_ELEMENTS if elements == [ALL_ELEMENTS] else tuple(elements),
    )
    record = serialize_model(restore_model_state(selected.state), selected.params)
    merged = BaseModelDP.deserialize(record["model"])
    merge_experts(merged, scenario)

    # === Step 3. Build the merged model from its parameters ===
    params = merged_model_params(selected.params, merged)
    record["model"] = merged.serialize()
    record["model_def_script"] = params
    result = deserialize_export_model(record)
    state = ModelState(result, model_params=params).state_dict()
    with staged_model_path(output) as staged:
        torch.save({"model": state}, staged)
    log.info(
        "Saved merged model to %s. Elements retaining individual weight increments: %s.",
        output,
        " ".join(elements) or "none",
    )
