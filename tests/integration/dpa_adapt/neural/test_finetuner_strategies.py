# SPDX-License-Identifier: LGPL-3.0-or-later
"""Joint training configuration and the inherited auxiliary potential."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    checkpoint,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.infer import (
    open_session,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from dpa_adapt import (
    DPATrainer,
    NeuralModel,
)
from dpa_adapt.neural.joint_task import (
    MFTFineTuner,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.pretrained import systems_npy as systems_npy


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
                "moe": {"n_experts": 0, "element": True, "mat_prob": 0.37},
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

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )
    from deepmd.dpmodel.definition.bridging import (
        expand_bridging_method,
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
    model = build(params)
    if "moe" in descriptor:
        increments = model.get_descriptor().branch_local_parameters()
        assert increments
        generator = torch.Generator(device=increments[0].device).manual_seed(1)
        with torch.no_grad():
            for parameter in (*increments, *model.get_descriptor().element_banks()[0]):
                parameter.normal_(std=0.05, generator=generator)
    state = TaskModels(model, params).state_dict()
    torch.save({"model": state}, source_path)
    from tests.integration.dpa_adapt.fixtures.systems import (
        write_system,
    )

    coords = np.zeros((8, 2, 3))
    coords[:, 1, 0] = 0.8
    system = write_system(
        tmp_path / "short", nframes=8, coord=coords.reshape(8, 6), gap=np.full(8, 3.6)
    )
    trainer = DPATrainer(
        source_path,
        freeze_backbone=True,
        train_systems=system,
        valid_systems=systems_npy[0],
        property_name="gap",
        fitting_net_params={"precision": "float64"},
        max_steps=2,
        batch_size=8,
        output_dir=str(tmp_path / "out"),
    )
    batch = AtomicFrames(
        coords,
        [0, 1],
        type_map=("H", "O"),
        cell=np.tile(10 * np.eye(3), (8, 1, 1)),
        pbc=True,
    )
    with open_session(source_path) as source:
        expected_features = source.predict(batch, features=("descriptor",))[
            "descriptor"
        ]

    from torch.nn.modules.module import (
        register_module_forward_pre_hook,
    )
    from torch.optim.optimizer import (
        register_optimizer_step_pre_hook,
    )

    from deepmd.dpmodel.fitting.heads.property import (
        PropertyFittingNet,
    )

    features = []
    updates = []

    def observe(module: torch.nn.Module, args: tuple) -> None:
        # The property head receives the invariant features of every physical node.
        if (
            isinstance(module, PropertyFittingNet)
            and torch.is_grad_enabled()
            and len(args[1]) == 16
        ):
            # Restore the requested H, O order from the training type order.
            order = args[1].reshape(8, 2).argsort(dim=1, descending=True)
            values = args[0].detach().reshape(8, 2, -1)
            features.append(
                values[torch.arange(8), order.T].transpose(0, 1).cpu().numpy()
            )

    def verify_step(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        assert len(features) == len(updates) + 1
        np.testing.assert_allclose(
            features[-1], expected_features, rtol=1e-10, atol=1e-12
        )
        updates.append(len(features))

    with (
        register_module_forward_pre_hook(observe),
        register_optimizer_step_pre_hook(verify_step),
    ):
        trained = trainer.fit()
    assert updates == [1, 2]
    path = trained.checkpoint.path
    coords = np.zeros((2, 3, 3))
    coords[:, 1:, 0] = [[0.23, 2.0], [1.3, 2.8]]
    frames = AtomicFrames(coords, [0, 1, 1])
    with open_session(source_path) as source, open_session(path) as fitted:
        np.testing.assert_allclose(
            fitted.predict(batch, features=("descriptor",))["descriptor"],
            expected_features,
            rtol=1e-10,
            atol=1e-12,
        )
        before = source.predict(frames, features=("descriptor",))["descriptor"]
        after = fitted.predict(frames, features=("descriptor",))["descriptor"]
        if canonical:
            expected = fitted.predict(frames, outputs=("gap",))["gap"]
    np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-12)
    if canonical:
        with open_session(trained.freeze(tmp_path / "head.pt2")) as frozen:
            predicted = frozen.predict(frames, outputs=("gap",))["gap"]
        np.testing.assert_allclose(predicted, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("interaction", ["long_range", "use_srtab", "atom_ener"])
def test_auxiliary_potential(
    interaction: str, tmp_path: Path, pretrained: str, systems_npy: list[str]
) -> None:
    """Before training, the selected energy, force and virial survive joint setup."""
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
    from deepmd.train.prepare.transfer import (
        select_source,
    )

    _, params, _ = select_source(pretrained, "selected")
    if interaction == "long_range":
        params["descriptor"] = {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        }
        params["long_range"] = {
            "type": "latent_charge",
            "charge_net": {"neuron": [8], "seed": 43},
            "kernel": {"type": "les", "alpha": 0.8},
        }
        params["preset_out_bias"] = {"energy": [-1.0, -2.0]}
        params["fitting_net"]["vacuum_ref"] = True
    elif interaction == "use_srtab":
        table = tmp_path / "table.txt"
        table.write_text("0 3 2 1\n1 1 1 1\n2 0 0 0\n")
        params.update(use_srtab=str(table), sw_rmin=0.6, sw_rmax=2.0, smin_alpha=0.37)
    else:
        params["fitting_net"]["atom_ener"] = [None, 0.0]
        params["descriptor"]["exclude_types"] = []

    original = build(params).eval()
    checkpoint = tmp_path / "energy.pt"
    torch.save({"model": TaskModels(original, params).state_dict()}, checkpoint)
    tuner = MFTFineTuner(
        str(checkpoint),
        property_name="gap",
        type_map=params["type_map"],
        fitting_net_params={"n_neuron": [16, 16], "seed": 97},
    )
    source, params, branch = select_source(tuner.pretrained, tuner.aux_branch)
    data = {"systems": systems_npy, "batch_size": 1}

    def recipe() -> dict:
        return tuner._build_config(params, data, data, None, branch)

    if interaction == "atom_ener":
        tuner.fitting_net_params = None
        tuner.type_map = ["O", "H"]

        def aux_references() -> list[float | None]:
            heads = recipe()["model"]["model_dict"]
            return heads["auxiliary"]["fitting_net"]["atom_ener"]

        tuner.fitting_net_params |= {"seed": 17}
        assert aux_references() == [0.0, None]
        tuner.fitting_net_params["atom_ener"][1] = 0.5
        assert aux_references() == [None, 0.5]
        tuner.fitting_net_params["atom_ener"] = [None, 0.0]
        assert aux_references() == [None, 0.0]
        tuner.fitting_net_params = None
        refs = tuner.fitting_net_params.pop("atom_ener")
        tuner.fitting_net_params.setdefault("atom_ener", refs)
        assert aux_references() == [None, 0.0]
        tuner.type_map = ["H"]
        tuner.fitting_net_params = None
        with pytest.raises(ValueError, match=r"atom_ener.*zero descriptor"):
            recipe()
        tuner.fitting_net_params["atom_ener"] = [0.0]
    config = recipe()
    assert "preset_out_bias" not in config["model"]["model_dict"]["property"]
    config, bindings = resolve_training(config, source)
    heads = config["model"]["model_dict"]
    if interaction == "atom_ener":
        assert "atom_ener" not in heads["property"]["fitting_net"]
        assert heads["auxiliary"]["fitting_net"]["atom_ener"] == [0.0]
    else:
        assert interaction not in heads["property"]
    assert heads["property"]["preset_out_bias"] is None
    target = build(heads["auxiliary"]).eval()
    transfer_finetune_weights(
        source, target, heads["auxiliary"], bindings.finetune_links["auxiliary"]
    )
    coords = original.atomic_model.out_bias.new_tensor(
        [[[0.0, 0.0, 0.0], [1.15, 0.0, 0.0], [0.0, 1.4, 0.0]]]
    )
    types = torch.tensor([[0, 1, 0]], device=coords.device)
    if interaction == "atom_ener":
        types = torch.zeros_like(types)
    expected = forward_graph(original, coords, types)
    actual = forward_graph(target, coords, types)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key])

    if interaction == "use_srtab":
        tuner.type_map = list(reversed(params["type_map"]))
        with pytest.raises(ValueError, match=r"use_srtab.*type_map"):
            recipe()
