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
from deepmd.dpmodel.utils.expert_route import (
    ExpertScenario,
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


def model_params(mode, top_k, *, modules=None, layers=None, mat_prob=0.0):
    options = {
        "mode": mode,
        "n_experts": 4,
        "rank": 2,
        "top_k": top_k,
        "mat_prob": mat_prob,
    }
    descriptor = {
        "type": "dpa4c",
        "rcut": 3.0,
        "channels": 8,
        "precision": "float64",
        "seed": 43,
    }
    fitting = {
        "type": "ener",
        "neuron": [16, 16, 16],
        "seed": 43,
        "precision": "float64",
        "vacuum_ref": True,
    }
    if modules is None:
        descriptor["element_experts"] = options
    elif modules:
        descriptor["element_experts"] = {**options, "modules": modules}
    if layers:
        fitting["element_experts"] = {**options, "layers": layers}
    return normalize(
        {
            "model": {
                "type_map": ["H", "C", "O"],
                "preset_out_bias": {"energy": {"H": -1.0, "C": -2.0, "O": -3.0}},
                "descriptor": descriptor,
                "fitting_net": fitting,
            },
            "learning_rate": {"start_lr": 1e-3},
            "loss": {},
            "training": {"training_data": {"systems": ["unused"]}, "numb_steps": 1},
        }
    )["model"]


def inputs():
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
    return coord, atype, box


@pytest.mark.parametrize(("mode", "top_k"), [("mole", 1), ("moe", 2), ("moe", None)])
def test_merge_element_experts(tmp_path, mode, top_k) -> None:
    params = model_params(mode, top_k)
    coord, atype, box = inputs()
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
        {"mode": "mole", "modules": ["pair", "pair"]},
        {"mode": "moe", "modules": ["charge"]},
        {"mode": "mole", "mat_prob": 1.0},
    ],
)
def test_invalid_element_experts(options) -> None:
    with pytest.raises(ValueError, match="element_experts"):
        DescrptDPA4C(3.0, 3, channels=8, element_experts=options)


SITES = ["type", "pair", "radial", "moment", "invariant"]


@pytest.mark.parametrize(
    ("mode", "modules", "layers"),
    [
        ("moe", SITES, [1, 2, 3]),
        ("mole", SITES, [1, 2, 3]),
        ("moe", ["pair", "moment"], []),
        ("mole", [], [1, 3]),
    ],
)
def test_multisite(tmp_path, mode, modules, layers, monkeypatch):
    params = model_params(mode, 2, modules=modules, layers=layers, mat_prob=0.37)
    model = get_model(copy.deepcopy(params)).to(DEVICE).eval()
    coord, atype, box = inputs()
    desc, fit = model.get_descriptor(), model.get_fitting_net()
    updates = [getattr(desc, name + "_experts") for name in modules]
    if layers:
        updates.extend(fit.layer_experts[i - 1] for i in layers)
    dense = get_model(model_params(mode, 2, modules=[])).to(DEVICE).eval()
    baseline = dense(coord, atype, box)
    initial = model(coord, atype, box)
    keys = ("energy", "force", "virial")
    for key in keys:
        torch.testing.assert_close(initial[key], baseline[key], rtol=1e-11, atol=1e-11)
    rng = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for update in updates:
            assert isinstance(update.router.adam_type_embedding, torch.nn.Parameter)
            update.up.w.copy_(0.2 * torch.randn(update.up.w.shape, generator=rng))
            torch.testing.assert_close(
                update.weights().sum(dim=-1), torch.ones_like(update.weights()[:, 0])
            )

    reference = model(coord, atype, box)
    assert not torch.allclose(reference["force"], baseline["force"])
    transform = coord.new_tensor([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]])
    rotated = model(
        coord.reshape(2, 3, 3) @ transform, atype, box.reshape(2, 3, 3) @ transform
    )
    torch.testing.assert_close(rotated["energy"], reference["energy"])
    torch.testing.assert_close(rotated["force"], reference["force"] @ transform)
    torch.testing.assert_close(
        rotated["virial"].reshape(-1, 3, 3),
        transform.T @ reference["virial"].reshape(-1, 3, 3) @ transform,
    )

    # One draw selects the plain and expert branches of a mixed batch, including
    # isolated references. Test parameter derivatives without an optimizer step.
    monkeypatch.setattr(
        "deepmd.dpmodel.atomic_model.dp_atomic_model.xp_uniform",
        lambda ref, n: ref.new_tensor([0.1, 0.9]),
    )
    mixed = model.train()(coord, atype, box)
    (mixed["energy"].sum() + mixed["force"].square().sum()).backward()
    for update in updates:
        for parameter in update.parameters():
            assert (
                parameter.grad is not None
                and parameter.grad.isfinite().all()
                and parameter.grad.abs().any()
            )

    checkpoint = tmp_path / "model.pt"
    torch.save(
        {"model": ModelWrapper(model.eval(), model_params=params).state_dict()},
        checkpoint,
    )
    for keep_all in (True, False):
        path = tmp_path / ("retained.pt" if keep_all else "plain.pt")
        flags = ["--elements", "all"] if keep_all else []
        main(["moe-merge", str(checkpoint), "-o", str(path), *flags])
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        assert all(".router." not in key for key in state)
        merged, cfg = load_checkpoint_model(state)
        merged = merged.to(DEVICE).eval()
        if not keep_all:
            assert "element_experts" not in cfg["descriptor"]
            assert "element_experts" not in cfg["fitting_net"]
        output = merged(coord, atype, box)
        for key in keys:
            if keep_all:
                torch.testing.assert_close(
                    output[key], reference[key], rtol=1e-10, atol=1e-10
                )
            row = int(keep_all)
            torch.testing.assert_close(
                mixed[key][row], output[key][row], rtol=1e-10, atol=1e-10
            )


def test_merge_requires_a_trained_plain_branch():
    params = model_params("mole", 2, modules=["radial"], layers=[2])
    model = get_model(params)
    for component in (model.get_descriptor(), model.get_fitting_net()):
        with pytest.raises(ValueError, match="mat_prob"):
            component.merge_experts(ExpertScenario())
        with pytest.raises(ValueError, match="--elements all"):
            component.merge_experts(ExpertScenario(elements=("H",)))
    with pytest.raises(ValueError, match="layers"):
        get_model(model_params("moe", 2, modules=[], layers=[4]))


def test_pair_compression_uses_effective_table():
    params = model_params("moe", 2, modules=["type", "pair"])
    params["descriptor"]["precision"] = "float32"
    desc = get_model(params).to(DEVICE).eval().get_descriptor()
    with torch.no_grad():
        desc.type_experts.up.w.fill_(0.2)
        desc.pair_experts.up.w.fill_(0.1)
        pre, shift = desc.effective_pair_latent(desc.effective_type_embedding())
        scale, bias, *_ = desc.pair_film.heads(pre, shift)
    desc.enable_compression(0.5)
    torch.testing.assert_close(
        desc.compress_pair_film, torch.stack((scale, bias), dim=-1)
    )
