# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C integration with the shared expert router, fitting and checkpoint merge."""

import copy

import numpy as np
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
from deepmd.pt_expt.kernels.graph_fitting import (
    fitting_eligible,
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


def model_params(modules, layers=(), *, rank=2, mat_prob=0.0, element_delta=True):
    options = {
        "n_experts": 4,
        "top_k": 2,
        "task": False,
        "element_delta": element_delta,
        "mat_prob": mat_prob,
    }
    if rank is not None:
        options["rank"] = rank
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
    if modules:
        descriptor["moe"] = {**options, "modules": modules}
    if layers:
        fitting["moe"] = {**options, "layers": list(layers)}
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


SITES = ["type", "pair", "radial", "moment", "invariant"]


@pytest.mark.parametrize(
    ("rank", "modules", "layers", "element_delta"),
    [
        (None, SITES, [1, 2, 3], False),
        (2, SITES, [1, 2, 3], False),
        (2, SITES, [1, 2, 3], True),
        (2, ["pair", "moment"], [], True),
        (2, [], [1, 3], False),
    ],
)
def test_multisite(tmp_path, rank, modules, layers, element_delta, monkeypatch):
    params = model_params(
        modules, layers, rank=rank, mat_prob=0.37, element_delta=element_delta
    )
    model = get_model(copy.deepcopy(params)).to(DEVICE).eval()
    coord, atype, box = inputs()
    desc, fit = model.get_descriptor(), model.get_fitting_net()
    assert not desc.branch_local_parameters() and not fit.branch_local_parameters()
    assert len(fit._expert_maps()) == len(layers)
    assert all(not layer.w.requires_grad for layer in desc._expert_maps())
    assert all(layer.w.requires_grad for layer in fit._expert_maps())
    for component in (desc, fit):
        if component.has_expert_router() and not element_delta:
            banks, _ = component.element_banks()
            assert len(banks) == 1 and banks[0] is component.expert_router.adamw_element
    dense = get_model(model_params([])).to(DEVICE).eval()
    check_expert_state(sorted(set(model.state_dict()) - set(dense.state_dict())), [])
    baseline = dense(coord, atype, box)
    initial = model(coord, atype, box)
    keys = ("energy", "force", "virial")
    for key in keys:
        torch.testing.assert_close(initial[key], baseline[key], rtol=1e-11, atol=1e-11)
    rng = torch.Generator().manual_seed(13)
    maps = [*desc._expert_maps(), *fit._expert_maps()]
    with torch.no_grad():
        for layer in maps:
            assert isinstance(layer.expert_weight, torch.nn.Parameter)
            assert (layer.expert_down is None) == (rank is None)
            layer.expert_weight.copy_(
                0.1 * torch.randn(layer.expert_weight.shape, generator=rng)
            )
            assert (layer.element_weight is not None) == element_delta
            assert (layer.element_bias is not None) == (
                element_delta and layer.has_bias()
            )
            if element_delta:
                layer.element_weight.copy_(
                    0.01 * torch.randn(layer.element_weight.shape, generator=rng)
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
    for layer in maps:
        for parameter in (layer.expert_weight, layer.expert_down):
            if parameter is not None:
                assert parameter.grad is not None and parameter.grad.isfinite().all()
    for component in (desc, fit):
        if component.has_expert_router():
            assert component.expert_router.adamw_head.grad is not None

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
        assert all(
            ".expert_router." not in key and ".expert_down" not in key for key in state
        )
        merged, cfg = load_checkpoint_model(state)
        merged = merged.to(DEVICE).eval()
        if not keep_all:
            assert "moe" not in cfg["descriptor"]
            assert "moe" not in cfg["fitting_net"]
        else:
            for component in (merged.get_descriptor(), merged.get_fitting_net()):
                assert all(
                    layer.element_weight is not None
                    for layer in component._expert_maps()
                )
            if layers:
                assert not fitting_eligible(merged.get_fitting_net())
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


@pytest.mark.parametrize(
    "moe",
    [
        {"modules": []},
        {"modules": ["type", "type"]},
        {"modules": ["charge"]},
        {"task": True},
        {"element": False},
    ],
)
def test_invalid_modules(moe):
    with pytest.raises(ValueError):
        DescrptDPA4C(3.0, 3, channels=8, moe=moe)


def test_merge_requires_a_trained_plain_branch():
    model = get_model(model_params(["radial"], [2]))
    for component in (model.get_descriptor(), model.get_fitting_net()):
        with pytest.raises(ValueError, match="mat_prob"):
            component.merge_experts(ExpertScenario())
    with pytest.raises(ValueError, match="layers"):
        get_model(model_params([], [4]))


def test_type_only_fold_without_mat():
    desc = DescrptDPA4C(
        3.0,
        3,
        channels=8,
        type_map=["H", "C", "O"],
        moe={"modules": ["type"], "mat_prob": 0.0, "rank": 2, "element_delta": False},
    )
    (layer,) = desc._expert_maps()
    layer.expert_weight.fill(0.1)
    folded = desc.merge_experts(ExpertScenario())
    assert not folded.has_experts()
    assert folded.serialize()["@version"] == 5
    np.testing.assert_allclose(
        folded.type_embedding.call(), desc.effective_type_embedding()
    )


def test_pair_compression_uses_effective_table():
    params = model_params(["type", "pair"])
    params["descriptor"]["precision"] = "float32"
    desc = get_model(params).to(DEVICE).eval().get_descriptor()
    with torch.no_grad():
        for layer in desc._expert_maps():
            layer.expert_weight.fill_(0.1)
        pre, shift = desc.effective_pair_latent(desc.effective_type_embedding())
        scale, bias, *_ = desc.pair_film.heads(pre, shift)
    desc.enable_compression(0.5)
    torch.testing.assert_close(
        desc.compress_pair_film, torch.stack((scale, bias), dim=-1)
    )
