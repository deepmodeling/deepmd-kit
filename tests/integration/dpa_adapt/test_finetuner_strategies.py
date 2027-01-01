# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt a real checkpoint with a frozen or trainable descriptor."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    checkpoint,
)
from deepmd.infer import (
    open_session,
)
from deepmd.structures import (
    AtomicFrames,
)
from dpa_adapt import (
    DPATrainer,
    NeuralModel,
)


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
    decoy = output / "model.ckpt-99.pt"
    decoy.touch()
    trainer = DPATrainer(
        pretrained,
        init_branch="source",
        freeze_backbone=strategy == "frozen_head",
        train_systems=systems_npy[0],
        valid_systems=systems_npy[1],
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

        descriptor = checkpoint.read(pretrained).restore("selected").get_descriptor()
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
            trained = trainer.fit()
        assert gradients[0] > 0
    else:
        trained = trainer.fit()
    path = trained.checkpoint.path
    assert path == output / "model.ckpt-2.pt"
    assert decoy.read_bytes() == b""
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
    if strategy == "frozen_head":
        # Both like-species pairs are excluded, at different levels of the model.
        coords = np.zeros((1, 4, 3))
        coords[0, :, 0] = [0.0, 0.8, 1.5, 2.1]
        frames = AtomicFrames(coords, [0, 0, 1, 1], type_map=("H", "O"))
        with (
            open_session(pretrained, task="selected") as source,
            open_session(path) as fitted,
        ):
            before = source.predict(frames, features=("descriptor",))["descriptor"]
            after = fitted.predict(frames, features=("descriptor",))["descriptor"]
        np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-12)
    else:
        descriptor = checkpoint.read(path).restore().get_descriptor()
        updated = descriptor.repflows.edge_embd.w
        assert (initial - updated).abs().max() > 1e-8

    result = trained.evaluate(systems_npy)
    np.testing.assert_allclose(result.labels[:, 0], [3.0, 3.4, 3.6])
    assert result.predictions.shape == (3, 1)
    assert result.n_frames == 3
    assert result.n_systems == 2
    errors = result.predictions - result.labels
    assert result.mae == pytest.approx(np.mean(np.abs(errors)))
    assert result.rmse == pytest.approx(np.sqrt(np.mean(errors**2)))
    Path(pretrained).unlink()
    reopened = NeuralModel.load(output)
    assert reopened == trained
    (Path(systems_npy[1]) / "set.000/gap.npy").unlink()
    partial = reopened.evaluate(systems_npy)
    np.testing.assert_array_equal(partial.comparable, [True, True, False])
    assert partial.n_frames == 3 and partial.n_valid == 2
    assert partial.mae == pytest.approx(np.abs(errors[:2]).mean())
    (Path(systems_npy[0]) / "set.000/gap.npy").unlink()
    predictions = reopened.predict(str(tmp_path / "system_*"))
    np.testing.assert_allclose(predictions, result.predictions)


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
    system = systems_npy[1]
    trainer = DPATrainer(
        source_path,
        freeze_backbone=True,
        train_systems=system,
        valid_systems=systems_npy[0],
        property_name="gap",
        fitting_net_params={"precision": "float64"},
        max_steps=1,
        batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    # A single short O-H contact would move the data edge of a trainable descriptor.
    np.save(Path(system) / "set.000" / "coord.npy", [[0.0, 0.0, 0.0, 0.8, 0.0, 0.0]])
    trained = trainer.fit()
    path = trained.checkpoint.path
    coords = np.zeros((2, 3, 3))
    coords[:, 1:, 0] = [[0.23, 2.0], [1.3, 2.8]]
    frames = AtomicFrames(coords, [0, 1, 1])
    with open_session(source_path) as source, open_session(path) as fitted:
        before = source.predict(frames, features=("descriptor",))["descriptor"]
        after = fitted.predict(frames, features=("descriptor",))["descriptor"]
        if canonical:
            expected = fitted.predict(frames, outputs=("gap",))["gap"]
    np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-12)
    if canonical:
        with open_session(trained.freeze(tmp_path / "head.pt2")) as frozen:
            predicted = frozen.predict(frames, outputs=("gap",))["gap"]
        np.testing.assert_allclose(predicted, expected, rtol=1e-10, atol=1e-12)
