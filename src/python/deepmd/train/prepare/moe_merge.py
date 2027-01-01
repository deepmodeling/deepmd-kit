# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fold one task and its expert coefficients into a reusable checkpoint.

The merged model retains the original type map. Selected elements keep their
individual weight increments. Other elements use only the shared weights.
"""

import logging

from deepmd import (
    checkpoint,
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
    Save a single-task model with experts merged for one scenario.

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
        If the source is not a model checkpoint, the branch of
        a multi-task checkpoint is not given or unknown, a branch is given for
        a single-task checkpoint, ``all`` is given next to other elements, or
        the model cannot be merged for the scenario.
    NotImplementedError
        If the model is not built from one top-level descriptor and fitting.
    """
    from deepmd.dpmodel.model.expert_merge import (
        merge_experts,
        merged_model_params,
    )
    from deepmd.dpmodel.nn.expert_route import (
        ALL_ELEMENTS,
        ExpertScenario,
    )
    from deepmd.pretrained import (
        resolve_model_path,
    )

    # === Step 1. Load the MoE model ===
    source = resolve_model_path(input_file, suffixes=(".pt",))
    check_checkpoint_output(source, output)
    saved = checkpoint.read(source)
    name = saved.tasks.resolve(head, require_explicit=True)
    if name is None and head is not None:
        raise ValueError(
            f"--task selects a branch of a multi-task checkpoint. "
            f"'{input_file}' is a single-task checkpoint."
        )

    # === Step 2. Fold the selected task at fixed conditions ===
    elements = list(elements or [])
    if ALL_ELEMENTS in elements and len(elements) > 1:
        raise ValueError(
            f"Use '--elements {ALL_ELEMENTS}' alone or list individual elements."
        )
    scenario = ExpertScenario(
        charge_spin=charge_spin,
        elements=ALL_ELEMENTS if elements == [ALL_ELEMENTS] else tuple(elements),
    )
    merged = saved.restore(name)
    merge_experts(merged, scenario)

    # === Step 3. Save the merged definition and state without training progress ===
    merged.definition = merged_model_params(merged.definition, merged)
    checkpoint.write(output, merged)
    log.info(
        "Saved merged model to %s. Elements retaining individual weight increments: %s.",
        output,
        " ".join(elements) or "none",
    )
