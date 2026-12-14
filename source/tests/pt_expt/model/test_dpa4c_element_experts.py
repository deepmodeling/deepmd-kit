# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-task DPA4C element experts and exact folding into a plain checkpoint."""

import copy

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.model.expert_merge import (
    check_expert_state,
)
from deepmd.pt_expt.entrypoints.main import (
    load_checkpoint_model,
    main,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt_expt.utils.env import (
    DEVICE,
)
from deepmd.utils.argcheck import (
    normalize,
)


@pytest.mark.parametrize(("mode", "top_k"), [("mole", 1), ("moe", 2), ("moe", None)])
def test_merge_element_experts(tmp_path, mode, top_k) -> None:
    params = normalize(
        {
            "model": {
                "type_map": ["H", "C", "O"],
                "preset_out_bias": {"energy": {"H": -1.0, "C": -2.0, "O": -3.0}},
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": 3.0,
                    "channels": 8,
                    "precision": "float64",
                    "seed": 43,
                    "element_experts": {
                        "mode": mode,
                        "n_experts": 4,
                        "rank": 2,
                        "top_k": top_k,
                    },
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [16, 16],
                    "seed": 43,
                    "precision": "float64",
                    "vacuum_ref": True,
                },
            },
            "learning_rate": {"start_lr": 1e-3},
            "loss": {},
            "training": {"training_data": {"systems": ["unused"]}, "numb_steps": 1},
        }
    )["model"]
    model = get_model(copy.deepcopy(params)).to(DEVICE)
    desc = model.get_descriptor()
    experts = desc.type_experts
    initial = desc.type_embedding.call().detach().clone()
    torch.testing.assert_close(desc.effective_type_embedding(), initial, atol=0, rtol=0)
    assert not desc.needs_frame_expert_condition(training=True)
    with torch.no_grad():
        experts.up.w.copy_(
            torch.linspace(-0.5, 0.7, experts.up.w.numel()).reshape_as(experts.up.w)
        )

    # Compute the mixture independently, including the top-k mask and padding.
    logits = experts.router.adam_type_embedding
    weights = logits.softmax(dim=-1)
    if top_k is not None:
        chosen = logits.topk(top_k, dim=-1).indices
        weights = torch.zeros_like(weights).scatter(
            1, chosen, weights.gather(1, chosen)
        )
    expected = initial.clone()
    for e in range(experts.n_experts):
        part = slice(e * experts.rank, (e + 1) * experts.rank)
        hidden = initial[:-1] @ experts.down.w[:, part]
        if mode == "moe":
            hidden = torch.nn.functional.silu(hidden)
        expected[:-1] += weights[:, e : e + 1] * (hidden @ experts.up.w[part])
    torch.testing.assert_close(desc.effective_type_embedding(), expected)
    assert not torch.equal(initial, expected)

    coord = torch.tensor(
        [
            [0.2, 0.3, 0.5, 1.2, 0.8, 0.4, 0.3, 1.6, 0.9],
            [0.5, 0.2, 0.1, 1.4, 0.4, 0.8, 0.1, 1.3, 0.2],
        ],
        dtype=torch.float64,
        device=DEVICE,
    )
    atype = torch.tensor([[0, 2, 1], [1, 2, 0]], device=DEVICE)
    box = (
        (torch.eye(3, dtype=coord.dtype, device=DEVICE) * 8).reshape(1, 9).repeat(2, 1)
    )
    pred = model.train()(coord, atype, box)
    (pred["energy"].sum() + pred["force"].square().sum()).backward()
    for parameter in experts.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().any()
    pred = model.eval()(coord, atype, box)
    checkpoint, output = tmp_path / "expert.pt", tmp_path / "plain.pt"
    torch.save(
        {"model": ModelWrapper(model, model_params=params).state_dict()}, checkpoint
    )
    main(["moe-merge", str(checkpoint), "-o", str(output)])
    state = torch.load(output, map_location="cpu", weights_only=True)["model"]
    merged, plain_params = load_checkpoint_model(state)
    merged = merged.to(DEVICE).eval()
    assert "element_experts" not in plain_params["descriptor"]
    expert_keys = set(model.state_dict())
    plain_keys = set(merged.state_dict())
    check_expert_state(
        sorted(expert_keys - plain_keys), sorted(plain_keys - expert_keys)
    )
    assert all("type_experts" not in key for key in state)
    assert merged.get_descriptor().serialize()["@version"] == 5
    torch.testing.assert_close(merged.get_descriptor().type_embedding.call(), expected)
    actual = merged(coord, atype, box)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], pred[key], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "other"},
        {"mode": "moe", "n_experts": 0},
        {"mode": "mole", "rank": 0},
        {"mode": "moe", "top_k": 0},
        {"mode": "moe", "top_k": 5},
    ],
)
def test_invalid_element_experts(options) -> None:
    with pytest.raises(ValueError, match="element_experts"):
        DescrptDPA4C(3.0, 3, channels=8, element_experts=options)
