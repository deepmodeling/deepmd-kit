# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer a Uni-Mol encoder to supervised property fitting."""

import json
from copy import (
    deepcopy,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.train.prepare.finetune import (
    transfer_finetune_weights,
)
from deepmd.train.prepare.inheritance import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from tests.cases.data.paths import (
    EXAMPLES,
)


def test_unimol_encoder_transfer() -> None:
    """Reordering elements must preserve the learned token and pair tables."""
    example = EXAMPLES / "training" / "unimol"
    params = json.loads((example / "input.json").read_text())["model"]
    pretrain = build(deepcopy(params))
    saved = TaskModels(pretrain, params)
    source = TrainingSource("", "finetune", params, saved.state_dict())
    target = json.loads((example / "property.json").read_text())["model"]
    target["type_map"] = ["O", "C"]
    target, rules = get_finetune_rules(source, target, change_model_params=True)
    model = build(deepcopy(target)).eval()
    fresh = deepcopy(model.get_fitting_net().state_dict())
    transfer_finetune_weights(source, model, target, rules["Default"])
    descriptor = model.get_descriptor()
    assert descriptor.type_to_token.tolist() == [6, 4]
    assert descriptor.virtual_token_position == "centroid"
    torch.testing.assert_close(
        dict(descriptor.named_parameters()),
        dict(pretrain.get_descriptor().named_parameters()),
    )
    torch.testing.assert_close(model.get_fitting_net().state_dict(), fresh)

    # The source uses the origin of centered molecules. The property task
    # requests the centroid even when inheriting the encoder architecture.
    coords = descriptor.embed_tokens.w.new_tensor(
        [[[-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, -0.5, 0.0]]]
    )
    types = torch.tensor([[0, 1, 0]], device=coords.device)
    shift = coords.new_tensor([7.0, -3.0, 4.0])
    torch.testing.assert_close(
        forward_graph(model, coords, types)["band_prop"],
        forward_graph(model, coords + shift, types)["band_prop"],
    )

    tokens = descriptor.vocabulary.copy()
    tokens[4], tokens[6] = tokens[6], tokens[4]
    for override, reason in (
        ({"type_map_tokens": tokens}, "vocabulary"),
        ({"encoder_layers": 1}, "encoder_layers"),
    ):
        invalid = deepcopy(target)
        invalid["descriptor"].update(override)
        with pytest.raises(ValueError, match=reason):
            transfer_finetune_weights(
                source, build(deepcopy(invalid)), invalid, rules["Default"]
            )

    # A source mapping inconsistent with the stored vocabulary must fail
    # before remapping the target could hide the swapped C and O rows.
    state = saved.state_dict()
    key = next(key for key in state if key.endswith(".type_to_token"))
    state[key] = state[key][[0, 3, 2, 1, 4]]
    inconsistent = TrainingSource("", "finetune", params, state)
    with pytest.raises(ValueError, match="type_to_token"):
        transfer_finetune_weights(inconsistent, model, target, rules["Default"])
