# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt a real checkpoint with a frozen or trainable descriptor."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.infer import (
    DeepEval,
)
from dpa_adapt import (
    DPAFineTuner,
    DPATrainer,
)


def test_strategy_validation() -> None:
    with pytest.raises(ValueError, match="strategy"):
        DPAFineTuner("model.pt", strategy="nonexistent")
    assert DPAFineTuner("model.pt").strategy == "frozen_sklearn"


@pytest.mark.parametrize("strategy", ["frozen_head", "finetune"])
def test_train_selected_descriptor(
    strategy: str, pretrained: str, systems_npy: list[str], tmp_path: Path
) -> None:
    """A fresh property head must use the chosen descriptor, including its weights."""
    width = 1 if strategy == "finetune" else 0
    if width:
        for system in systems_npy:
            folder = Path(system) / "set.000"
            np.save(folder / "fparam.npy", np.load(folder / "gap.npy"))
    output = tmp_path / "out"
    output.mkdir()
    # A shorter checkpoint does not satisfy the requested training length.
    (output / "model.ckpt-1.pt").touch()
    tuner = DPAFineTuner(
        pretrained,
        model_branch="source" if strategy == "frozen_head" else "first",
        strategy=strategy,
        init_branch=None if strategy == "frozen_head" else "source",
        type_map=["O", "H"] if strategy == "frozen_head" else None,
        property_name="gap",
        fparam_dim=width,
        fitting_net_params={"neuron": [8, 8], "precision": "float64"},
        max_steps=2,
        batch_size=1,
        output_dir=str(output),
    )
    if strategy == "finetune":
        import torch
        from torch.optim.optimizer import (
            register_optimizer_step_pre_hook,
        )

        with DeepEval(pretrained, head="selected") as source:
            descriptor = source.get_model().get_descriptor()
            initial = descriptor.repflows.edge_embd.w.detach().clone()
        gradients = []

        def verify_transfer(
            optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
        ) -> None:
            if gradients:
                return
            (weight,) = (
                p
                for group in optimizer.param_groups
                for p in group["params"]
                if p.shape == initial.shape and torch.equal(p, initial)
            )
            assert weight.grad is not None
            gradients.append(weight.grad.abs().max().item())

        with register_optimizer_step_pre_hook(verify_transfer):
            checkpoint = tuner.fit(systems_npy, valid_data=systems_npy)
        assert gradients[0] > 0
    else:
        checkpoint = tuner.fit(systems_npy, valid_data=systems_npy)
    assert checkpoint == str(output / "model.ckpt-2.pt")
    config = json.loads((output / "input.json").read_text())
    expected_map = ["O", "H"] if strategy == "frozen_head" else ["H", "O"]
    assert config["model"]["type_map"] == expected_map
    descriptor = config["model"]["descriptor"]
    assert descriptor["repflow"]["n_dim"] == 16
    assert descriptor["activation_function"] == "silu"
    assert descriptor["trainable"] == (strategy == "finetune")
    fitting = config["model"]["fitting_net"]
    assert fitting["property_name"] == "gap"
    assert fitting["task_dim"] == 1
    assert fitting.get("numb_fparam", 0) == width
    assert fitting["intensive"] is True
    assert "dim_case_embd" not in fitting
    assert config["learning_rate"]["decay_steps"] == 1000
    assert config["training"]["gradient_max_norm"] == 5.0
    assert config["loss"] == {
        "type": "property",
        "loss_func": "mse",
        "metric": ["mae", "rmse"],
    }
    # Both like-species pairs are excluded, at different levels of the model.
    coords = np.zeros((1, 4, 3))
    coords[0, :, 0] = [0.0, 0.8, 1.5, 2.1]
    species = ["H", "H", "O", "O"]
    with (
        DeepEval(pretrained, head="selected") as source,
        DeepEval(checkpoint) as fitted,
    ):
        before = source.eval_descriptor(coords, None, [0, 0, 1, 1])
        after = fitted.eval_descriptor(
            coords,
            None,
            [expected_map.index(t) for t in species],
            fparam=np.zeros((1, 1)) if width else None,
        )
        if strategy == "frozen_head":
            np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-12)
        else:
            updated = fitted.get_model().get_descriptor().repflows.edge_embd.w
            assert (initial - updated).abs().max() > 1e-8

    result = tuner.evaluate(systems_npy)
    np.testing.assert_allclose(result.labels[:, 0], [3.0, 3.4, 3.6])
    assert result.predictions.shape == (3, 1)
    assert result.n_frames == 3
    assert result.n_systems == 2
    errors = result.predictions - result.labels
    assert result.mae == pytest.approx(np.mean(np.abs(errors)))
    assert result.rmse == pytest.approx(np.sqrt(np.mean(errors**2)))
    trainer = DPATrainer(
        train_systems=systems_npy,
        valid_systems=systems_npy,
        type_map=["H", "O"],
        output_dir=str(output),
    )
    assert trainer.evaluate(str(tmp_path / "system_*")) == {
        key: result[key] for key in ("mae", "rmse", "n_frames", "n_systems")
    }


@pytest.mark.parametrize(
    ("canonical", "descriptor"),
    [
        (
            False,
            {
                "type": "dpa4",
                "channels": 16,
                "sel": 20,
                "mmax": 1,
                "n_blocks": 2,
                "moe": {"n_experts": 0, "element": False, "mat_prob": 0.0},
            },
        ),
        (True, {"type": "dpa4c", "channels": 8}),
    ],
    ids=["dpa4-moe", "dpa4c-canonical"],
)
def test_frozen_contact_geometry(
    canonical: bool, descriptor: dict, systems_npy: list[str], tmp_path: Path
) -> None:
    """Frozen features retain task increments and both sides of the contact clamp."""
    import torch

    from deepmd.config.bridging import (
        expand_bridging_method,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )

    params = {
        "type_map": ["O", "H"],
        "descriptor": {
            **descriptor,
            "rcut": 4.0,
            "lmax": 2,
            "n_radial": 8,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"neuron": [16, 16], "seed": 1},
        "bridging_method": "nlh",
        "bridging_clamp": 0.6,
        "bridging_support": 1,
    }
    if canonical:
        params = expand_bridging_method(params)
    source_path = str(tmp_path / "source.pt")
    model = get_model(params)
    if "moe" in descriptor:
        increments = model.get_descriptor().branch_local_parameters()
        assert increments
        generator = torch.Generator(device=increments[0].device).manual_seed(1)
        with torch.no_grad():
            for parameter in increments:
                parameter.normal_(std=0.05, generator=generator)
    state = ModelState(model, params).state_dict()
    torch.save({"model": state}, source_path)
    tuner = DPAFineTuner(
        source_path,
        strategy="frozen_head",
        property_name="gap",
        max_steps=1,
        batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    # A single short O-H contact would move the data edge of a trainable descriptor.
    system = systems_npy[1]
    np.save(Path(system) / "set.000" / "coord.npy", [[0.0, 0.0, 0.0, 0.8, 0.0, 0.0]])
    checkpoint = tuner.fit(system, valid_data=system)
    coords = np.zeros((2, 3, 3))
    coords[:, 1:, 0] = [[0.23, 2.0], [1.3, 2.8]]
    with (
        DeepEval(source_path) as source,
        DeepEval(checkpoint) as fitted,
    ):
        before = source.eval_descriptor(coords, None, [0, 1, 1])
        after = fitted.eval_descriptor(coords, None, [0, 1, 1])
        if canonical:
            expected_prop = fitted.eval(coords, None, [0, 1, 1])[0]
    np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-12)
    if canonical:
        frozen_path = tuner.freeze(tmp_path / "dpa4c_head.pte")
        assert frozen_path == str((tmp_path / "dpa4c_head.pte").absolute())
        with DeepEval(frozen_path) as frozen:
            np.testing.assert_allclose(
                frozen.eval(coords, None, [0, 1, 1])[0],
                expected_prop,
                rtol=1e-10,
                atol=1e-12,
            )
