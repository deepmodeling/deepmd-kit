# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
import shutil
import tempfile
import unittest
from contextlib import (
    chdir,
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.checkpoint import (
    read,
    write,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.finetune import (
    finetune_definition,
    prepare_finetune_layout,
    transfer_finetune_weights,
)
from deepmd.train.prepare.inheritance import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    REFERENCE,
    WATER_TRAIN,
)
from tests.cases.data.water import (
    water_inputs,
)
from tests.cases.model_inputs.dpa3 import (
    descriptor_dpa3,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.npy import (
    _generate_random_data_dir,
    write_system,
)
from tests.cases.training.multitask import (
    _descriptor_dpa1,
    _make_multitask_config,
)
from tests.python.train.finetune.inputs import (
    finetune_config,
)
from tests.python.train.finetune.transfer import (
    EnergyTransfer,
    _check_transfer,
    _network_parameters,
)
from tests.python.train.finetune.transfer import (
    _training_directory as _training_directory,
)


def test_initialization_preserves_numbered_species() -> None:
    """A source script cannot reinterpret numbered atoms before opening the data."""
    model = se_a_water_model()
    write("source.pt", build(model))
    source = TrainingSource.load(init_model="source.pt")
    config = finetune_config("unnamed", model)
    target = config["model"]
    target["type_map"] = ["H", "O"]
    for inherit in (False, True):
        with pytest.raises(
            ValueError, match=r"type_map .*H.*O.*ordered type_map .*O.*H"
        ):
            resolve_training(config, source, use_pretrain_script=inherit)

    del target["type_map"]
    resolved, _ = resolve_training(config, source, use_pretrain_script=True)
    assert resolved["model"]["type_map"] == ["O", "H"]
    target["type_map"] = ["O", "H"]
    resolved, _ = resolve_training(config, source, use_pretrain_script=True)
    assert resolved["model"]["type_map"] == ["O", "H"]

    config = finetune_config(WATER_TRAIN, model)
    config["model"]["descriptor"]["sel"] = [12, 6]
    with pytest.raises(ValueError, match=r"sel=.*12, 6.*6, 12"):
        Trainer(*resolve_training(config, source), compute_neighbor_stats=False)


def test_initialization_checks_named_source_tasks() -> None:
    """A top-level type map constrains every branch of an inherited definition."""
    model = se_a_water_model()
    write("named.pt", {name: build(model) for name in ("model_1", "model_2")})
    source = TrainingSource.load(init_model="named.pt")
    config = _make_multitask_config(model["descriptor"])
    config["model"] = {"type_map": ["H", "O"]}
    with pytest.raises(ValueError, match="ordered type_map"):
        resolve_training(config, source, use_pretrain_script=True)
    config["model"] = {"model_dict": {"other": {"type_map": ["O", "H"]}}}
    with pytest.raises(ValueError, match="task 'other'"):
        resolve_training(config, source, use_pretrain_script=True)


def test_inherited_embedding_layout() -> None:
    """An omitted constructor option must keep its actual element indexing."""
    model = se_a_water_model()
    del model["descriptor"]["type_one_side"]
    original = build(model)
    write("source.pt", original)
    source = TrainingSource.load(finetune_model="source.pt")
    config = finetune_config(WATER_TRAIN, {"type_map": model["type_map"]})
    resolved, bindings = resolve_training(config, source, use_pretrain_script=True)
    with closing(Trainer(resolved, bindings, compute_neighbor_stats=False)) as trainer:
        target = trainer.tasks["Default"].model
        torch.testing.assert_close(
            target.get_descriptor().state_dict(),
            original.get_descriptor().state_dict(),
            rtol=0,
            atol=0,
            check_device=False,
        )


@pytest.mark.parametrize(
    "head",
    [
        {"type": "property", "property_name": "gap", "task_dim": 1},
        {"type": "ener", "neuron": [16, 16, 1]},
        {"type": "ener", "activation_function": "silu"},
    ],
)
def test_finetune_rejects_incompatible_readout(head: dict) -> None:
    """Neither a different observable nor an extra hidden layer can reuse the head."""
    model = se_a_water_model()
    write("source.pt", build(model))
    source = TrainingSource.load(finetune_model="source.pt")
    model["fitting_net"].update(head, trainable=False)
    init = TrainingSource.load(init_model="source.pt")
    with pytest.raises(ValueError, match=r"fitting_net.*RANDOM"):
        init.restore_weights(TaskModels(build(model)))
    for name in ("Default", "RANDOM"):
        target, rules = get_finetune_rules(
            source, model, source_task=name, change_model_params=False
        )
        network = build(target).to(default_device())
        if name == "Default":
            with pytest.raises(ValueError, match=r"fitting_net.*RANDOM"):
                transfer_finetune_weights(source, network, target, rules["Default"])
        else:
            before = deepcopy(network.atomic_model.fitting_net.state_dict())
            transfer_finetune_weights(source, network, target, rules["Default"])
            torch.testing.assert_close(
                network.atomic_model.fitting_net.state_dict(), before
            )


def test_hybrid_finetune_slot_cutoff(tmp_path: Path) -> None:
    """An unchanged hybrid retains the source slots through a training step."""
    source = TrainingSource.load(
        finetune_model=str(REFERENCE / "pt_expt" / "hybrid.pt")
    )
    coords = np.zeros((2, 6))
    coords[:, 3] = [1.25, 5.0]
    data = write_system(
        tmp_path / "cn",
        np.array([0, 1]),
        [
            {
                "box": np.tile(24 * np.eye(3).ravel(), (2, 1)),
                "coord": coords,
                "energy": np.zeros(2),
                "force": np.zeros_like(coords),
            }
        ],
    )
    config = finetune_config(data, source.model_params)
    config["model"]["descriptor"]["list"][1]["trainable_ln"] = False

    def predict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
        coord = torch.tensor(coords.reshape(2, 2, 3), device=default_device())
        types = torch.tensor([[0, 1], [0, 1]], device=default_device())
        result = forward_graph(model, coord, types)
        energy = result["energy"].detach()
        return {
            "energy_difference": energy[1] - energy[0],
            "force": result["force"].detach(),
            "virial": result["virial"].detach(),
        }

    reference, _ = source.restore_finetune_model("Default")
    expected = predict(reference.to(default_device()))
    with closing(Trainer(*resolve_training(config, source))) as trainer:
        model = trainer.tasks["Default"].model
        # Residual calibration shifts both energies by the same constant.
        torch.testing.assert_close(predict(model), expected)
        trainer.run()
        updated = predict(model)
        assert not torch.allclose(updated["force"], expected["force"])
    restored = read("model.ckpt.pt").restore().eval()
    torch.testing.assert_close(predict(restored.to(default_device())), updated)

    # A deliberately changed cutoff uses the target's slot convention.
    config["model"]["descriptor"]["list"][1]["rcut"] = 4.25
    config["training"]["save_ckpt"] = "changed"
    target = build(config["model"]).to(default_device())
    target.load_state_dict(reference.state_dict())
    with closing(Trainer(*resolve_training(config, source))) as trainer:
        torch.testing.assert_close(
            predict(trainer.tasks["Default"].model), predict(target)
        )


class TestEnergyModelDPA1(EnergyTransfer):
    def test_finetune_change_type(self) -> None:
        """Remapping the same source head preserves its predictions across targets."""
        data_types = self.config["model"]["type_map"]
        coordinates, type_ids, cells = water_inputs()
        box = torch.as_tensor(cells, dtype=torch.float64, device=default_device())
        coords = torch.as_tensor(
            coordinates, dtype=torch.float64, device=default_device()
        )
        types = torch.as_tensor(type_ids, dtype=torch.int64, device=default_device())

        def predict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
            indices = torch.tensor(
                [model.get_type_map().index(name) for name in data_types],
                device=default_device(),
            )
            model.eval()
            return forward_graph(
                model, coords.clone().requires_grad_(True), indices[types], box=box
            )

        # The graph path uses unordered atomic additions on CUDA.
        tol = 1e-10 if default_device().type == "cpu" else 1e-5
        config = deepcopy(self.config)
        config["training"]["save_ckpt"] = "source/model.ckpt"
        config["model"]["type_map"] = ["O", "H", "B"]
        config["model"]["descriptor"]["exclude_types"] = [[0, 0], [2, 2]]
        trainer = Trainer(*resolve_training(config))
        trainer.run()
        reference = predict(trainer.tasks["Default"].model)
        source = TrainingSource.load(finetune_model="source/model.ckpt.pt")

        # Each input uses one type map. Dropping a type must leave the source
        # intact for an independent transfer to a larger element table.
        maps = {
            "original": ["O", "H", "B"],
            "permuted": ["H", "O", "B"],
            "subset": ["H", "O"],
            "extended": ["H", "X1", "X2", "O", "B"],
        }
        adjusted = None
        for key, names in maps.items():
            config = deepcopy(self.config)
            config["model"]["type_map"] = names
            tuned = Trainer(*resolve_training(config, source, use_pretrain_script=True))
            self.addCleanup(tuned.close)
            task = tuned.tasks["Default"]
            target = task.model
            with self.subTest(task=key):
                self.assertEqual(target.get_type_map(), names)
                # A direct type change preserves the energy. Fine-tuning
                # adjusts only its per-element constant for the target data.
                direct = build(deepcopy(source.model_params)).to(default_device())
                TaskModels(direct).load_state_dict(source.model_state)
                direct.change_type_map(names, model_with_new_type_stat=target)
                raw = predict(direct)
                result = predict(target)
                if key == "original":
                    adjusted = result
                for field in ("energy", "force", "virial"):
                    torch.testing.assert_close(
                        raw[field], reference[field], rtol=tol, atol=tol
                    )
                    expected = adjusted if field == "energy" else reference
                    torch.testing.assert_close(
                        result[field], expected[field], rtol=tol, atol=tol
                    )


class TestFinetuneCLI(unittest.TestCase):
    """Transfer one pretrained checkpoint to independent target tasks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = WATER_TRAIN
        source = cls.enterClassContext(tempfile.TemporaryDirectory())
        with chdir(source):
            trainer = Trainer(*resolve_training(finetune_config(cls.data_dir)))
            trainer.run()
            cls.source_names = _network_parameters(trainer.wrapper)
            cls.checkpoint = os.path.join(source, "model.ckpt.pt")
            cls.pretrained = torch.load(
                cls.checkpoint, map_location="cpu", weights_only=True
            )["model"]

    def _run_finetune_cli(
        self, *, use_pretrain_script: bool, random: bool = False
    ) -> None:
        """Fine-tune in an isolated output directory and verify the chosen policy."""
        from deepmd.cli.main import (
            main,
        )

        config = finetune_config(self.data_dir)
        if use_pretrain_script:
            config["model"]["descriptor"]["channels"] = 16
        with open("finetune_input.json", "w") as handle:
            json.dump(config, handle)
        flags = ["train", "finetune_input.json", "--finetune", self.checkpoint]
        if use_pretrain_script:
            flags.append("--use-pretrain-script")
        if random:
            flags.extend(["--task", "RANDOM"])
        run = Trainer.run

        def check_and_train(trainer: Trainer) -> None:
            _check_transfer(
                trainer.wrapper,
                self.pretrained,
                self.source_names,
                random_target=trainer.wrapper.model_params if random else None,
            )
            run(trainer)

        with patch.object(Trainer, "run", check_and_train):
            main([*flags, "--skip-neighbor-stat"])

        state = torch.load(
            "model.ckpt.pt", map_location=default_device(), weights_only=True
        )["model"]
        model = build(state["_extra_state"]["model_params"]).to(default_device())
        wrapper = TaskModels(model)
        wrapper.load_state_dict(state, strict=True)
        self.assertEqual(tuple(model.get_out_bias().shape), (1, 2, 1))
        if use_pretrain_script:
            with open("out.json") as handle:
                output_config = json.load(handle)
            self.assertEqual(
                output_config["model"]["descriptor"]["channels"],
                self.pretrained["_extra_state"]["model_params"]["descriptor"][
                    "channels"
                ],
            )

    def test_finetune_cli(self) -> None:
        """Fine-tune a checkpoint with explicit or pretrained model configuration."""
        self._run_finetune_cli(use_pretrain_script=False)
        os.mkdir("inherit")
        with chdir("inherit"):
            self._run_finetune_cli(use_pretrain_script=True)

    def test_training_sources(self) -> None:
        """Resolve a .pt beside its deployment and reject explicit package paths."""
        from deepmd.cli.main import (
            main,
        )

        shutil.copyfile(self.checkpoint, "source.pt")
        Path("source.pt2").touch()
        source = TrainingSource.load(finetune_model="source")
        self.assertEqual(Path(source.path), Path("source.pt").absolute())
        for flag in ("--init-model", "--restart", "--finetune"):
            with self.assertRaisesRegex(ValueError, r"source\.pt2.*Expected \.pt"):
                main(["train", "input.json", flag, "source.pt2"])

    def test_finetune_shared_random_fitting(self) -> None:
        """Fresh tasks share trained weights and receive unoccupied case codes."""
        descriptor = se_a_water_model()["descriptor"]
        config = _make_multitask_config(descriptor, share_fitting=True)
        config["model"]["shared_dict"]["my_fitting"]["dim_case_embd"] = 3
        config["model"]["model_dict"]["model_1"]["finetune_head"] = "RANDOM"

        def finetune(checkpoint: str) -> Trainer:
            source = TrainingSource.load(finetune_model=checkpoint)
            trainer = Trainer(
                *resolve_training(deepcopy(config), source, use_pretrain_script=True)
            )
            self.addCleanup(trainer.close)
            return trainer

        # The initial pair selects RANDOM explicitly and implicitly.
        initial = finetune(self.checkpoint)
        left, right = (task.model.get_fitting_net() for task in initial.tasks.values())
        for name, parameter in left.nets.named_parameters():
            self.assertIs(right.nets.get_parameter(name), parameter)
        eye = torch.eye(3, dtype=left.case_embd.dtype, device=default_device())
        codes = torch.stack([left.case_embd, right.case_embd])
        torch.testing.assert_close(codes, eye[:2])
        initial.run()

        # Only model_2 inherits its network and code. The implicit RANDOM task
        # sorts before the owner and takes the first available column.
        training = config["training"]
        training["save_ckpt"] = "tuned/model.ckpt"

        def add_task(key: str) -> None:
            for tasks in (
                config["model"]["model_dict"],
                config["loss_dict"],
                training["model_prob"],
                training["data_dict"],
            ):
                tasks[key] = deepcopy(tasks["model_2"])
            training["data_dict"][key]["stat_file"] = f"./stat_files/{key}"

        add_task("model_0")
        trainer = finetune("model.ckpt.pt")
        fittings = [task.model.get_fitting_net() for task in trainer.tasks.values()]
        for fitting in fittings[1:]:
            for name, parameter in fittings[0].nets.named_parameters():
                self.assertIs(fitting.nets.get_parameter(name), parameter)
        torch.testing.assert_close(
            fittings[0].nets.state_dict(), right.nets.state_dict()
        )
        codes = torch.stack([fit.case_embd for fit in fittings])
        torch.testing.assert_close(codes, eye[[2, 1, 0]])

        # A third new task must not reuse the retained head's column.
        add_task("model_3")
        with self.assertRaisesRegex(ValueError, "dim_case_embd=3.*my_fitting.*4"):
            finetune("model.ckpt.pt")

    def test_finetune_random_fitting(self) -> None:
        """RANDOM reuses the descriptor and initializes a fresh fitting network."""
        self._run_finetune_cli(use_pretrain_script=False, random=True)


def test_shared_hybrid_children_use_the_retained_source() -> None:
    """A new task takes its shared feature segment from the owner's actual index."""
    base = se_a_water_model()
    first = base["descriptor"]
    second = {**first, "neuron": [4, 8], "seed": 17}
    branches = {
        "other": {**base, "descriptor": {"type": "hybrid", "list": [first, first]}},
        "model_2": {**base, "descriptor": {"type": "hybrid", "list": [first, second]}},
    }
    source_models = {key: build(params) for key, params in branches.items()}
    write("source.pt", source_models)
    source = TrainingSource.load(finetune_model="source.pt")
    config = _make_multitask_config(first)
    tasks = config["model"]["model_dict"]
    tasks["model_1"]["descriptor"] = {
        "type": "hybrid",
        "list": ["my_descriptor", first],
    }
    tasks["model_2"]["descriptor"] = {
        "type": "hybrid",
        "list": [first, "my_descriptor"],
    }
    resolved, bindings = resolve_training(config, source, use_pretrain_script=True)
    with closing(Trainer(resolved, bindings, compute_neighbor_stats=False)) as trainer:
        fresh = trainer.tasks["model_1"].model.get_descriptor().descrpt_list
        retained = trainer.tasks["model_2"].model.get_descriptor().descrpt_list
        assert next(fresh[0].parameters()) is next(retained[1].parameters())
        original = source_models["model_2"].get_descriptor().descrpt_list
        assert fresh[0].get_dim_out() == original[1].get_dim_out()
        torch.testing.assert_close(
            fresh[0].state_dict(), original[1].state_dict(), check_device=False
        )
        torch.testing.assert_close(
            fresh[1].state_dict(), original[0].state_dict(), check_device=False
        )


@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("standalone", ["model_1", "model_2"])
@pytest.mark.parametrize("inherit_script", [False, True])
def test_shared_descriptor_across_hybrid_boundary(
    standalone: str, inherit_script: bool, ranked: bool
) -> None:
    """A full descriptor can share a feature segment with a hybrid in either role."""
    base = se_a_water_model()
    first = {**_descriptor_dpa1, "attn_layer": 0} if ranked else base["descriptor"]
    second = {**first, "seed": 17}
    if inherit_script:
        second["neuron"] = [4, 8]
    saved = {
        "other": {**base, "descriptor": {"type": "hybrid", "list": [first, first]}},
        "model_2": {
            **base,
            "descriptor": second
            if standalone == "model_2"
            else {"type": "hybrid", "list": [first, second]},
        },
    }
    source_models = {key: build(params) for key, params in saved.items()}
    expected = source_models["model_2"].get_descriptor()
    if standalone == "model_1":
        expected = expected.descrpt_list[1]
    if ranked:
        expected.select_ranked_neighbors()
    write("shared.pt", source_models)
    source = TrainingSource.load(finetune_model="shared.pt")
    config = _make_multitask_config(first)
    tasks = config["model"]["model_dict"]
    hybrid = "model_2" if standalone == "model_1" else "model_1"
    tasks[hybrid]["descriptor"] = {"type": "hybrid", "list": [first, "my_descriptor"]}
    resolved, bindings = resolve_training(
        config, source, use_pretrain_script=inherit_script
    )
    if ranked:
        params = resolved["model"]["model_dict"]["model_1"]
        rule = bindings.finetune_links["model_1"]
        fresh = build(finetune_definition(source, params, rule))
        prepare_finetune_layout(source, fresh, rule)
        segment = fresh.get_descriptor()
        if hybrid == "model_1":
            assert not segment.descrpt_list[0].graph_lower_disabled
            segment = segment.descrpt_list[1]
        assert segment.graph_lower_disabled
    with closing(Trainer(resolved, bindings, compute_neighbor_stats=False)) as trainer:
        full = trainer.tasks[standalone].model.get_descriptor()
        child = trainer.tasks[hybrid].model.get_descriptor().descrpt_list[1]
        assert next(full.parameters()) is next(child.parameters())
        torch.testing.assert_close(
            full.state_dict(), expected.state_dict(), check_device=False
        )


def test_inherited_shared_descriptor_layout() -> None:
    """Inheritance can replace a shared descriptor with a single-child hybrid."""
    _generate_random_data_dir("data", [0, 1, 2], nframes=2, seed=1)
    first = {**se_a_water_model(), "descriptor": descriptor_dpa3}
    second = {**first, "descriptor": {"type": "hybrid", "list": [descriptor_dpa3]}}
    branches = {"model_1": first, "model_2": second}
    saved = TaskModels(
        {name: build(params) for name, params in branches.items()},
        {"model_dict": branches},
    )
    source = TrainingSource("", "finetune", saved.model_params, saved.state_dict())
    config = _make_multitask_config(descriptor_dpa3, "data")
    config["model"]["shared_dict"]["my_type_map"] = ["O", "H", "C"]
    with pytest.raises(TypeError, match="descriptors of the same type"):
        Trainer(*resolve_training(config, source, use_pretrain_script=True))
    assert not Path("stat_files").exists()


def test_finetune_new_element_statistics() -> None:
    """An inherited head keeps its known offsets and takes new rows from its target."""
    params = se_a_water_model()
    params["descriptor"] = {**descriptor_dpa3, "precision": "float64", "seed": 1}
    original = build(params)
    bias = original.get_out_bias()
    bias[0, :, 0] = bias.new_tensor([3.0, 4.0])
    saved = TaskModels({"model_1": original}, {"model_dict": {"model_1": params}})
    source = TrainingSource("", "finetune", saved.model_params, saved.state_dict())
    config = _make_multitask_config(params["descriptor"])
    config["model"]["shared_dict"]["my_type_map"] = ["H", "O", "C"]
    config["model"]["preset_out_bias"] = {"energy": [1.0, -2.0, -7.0]}
    for task in config["model"]["model_dict"].values():
        task["fitting_net"]["vacuum_ref"] = True
    with closing(Trainer(*resolve_training(config, source))) as trainer:
        for key, expected in (("model_1", [4, 3, -7]), ("model_2", [1, -2, -7])):
            model = trainer.tasks[key].model
            assert model.get_out_bias().flatten().tolist() == expected
            carbon = torch.tensor([[2]], device=default_device())
            result = forward_graph(
                model, model.get_out_bias().new_zeros((1, 1, 3)), carbon
            )
            assert result["energy"].item() == pytest.approx(-7.0)


@pytest.mark.parametrize("component", ["descriptor", "fitting_net"])
def test_finetune_retains_existing_expert_layout(component: str) -> None:
    """A target with fewer slots must not silently drop a trained expert."""
    params = dpa4_model_config()
    params[component]["moe"] = {"n_experts": 2}
    model = build(deepcopy(params))
    source = TrainingSource(
        "", "finetune", params, TaskModels(model, params).state_dict()
    )
    for experts in (None, 0):
        target = deepcopy(params)
        if experts is None:
            del target[component]["moe"]
        else:
            target[component]["moe"]["n_experts"] = experts
        target, rules = get_finetune_rules(source, target, change_model_params=False)
        with pytest.raises(ValueError, match=rf"{component}.*moe"):
            transfer_finetune_weights(source, build(target), target, rules["Default"])
