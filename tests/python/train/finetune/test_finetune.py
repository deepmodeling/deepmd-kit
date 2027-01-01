# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model transfer and fine-tuning from training checkpoints."""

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
from deepmd.checkpoint.definition import (
    restore_definition,
)
from deepmd.config.bridging import (
    expand_bridging_method,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.elements.prior import (
    element_prior,
)
from deepmd.dpmodel.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.tasks import (
    TaskModels,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train.loop import (
    Trainer,
)
from deepmd.train.prepare.finetune import (
    finetune_definition,
    transfer_finetune_weights,
)
from deepmd.train.prepare.inheritance import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.workflow import (
    resolve_training,
)

from ....cases.data.columns import (
    write_system,
)
from ....cases.data.water import (
    water_inputs,
)
from ....cases.models.bounded_descriptors import (
    DPA2_CONFIG,
    descriptor_dpa3,
)
from ....cases.models.bridging import (
    ZBL_CONFIG,
)
from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.models.dpa4c import _config as dpa4c_model_config
from ....cases.paths import (
    REFERENCE,
    SYNTHETIC_THREE_TYPE_TABLE,
    WATER_TRAIN,
)
from ....cases.training.config import (
    se_a_water_model,
)
from ....cases.training.finetune import (
    _make_config,
)
from ....cases.training.multitask import (
    _generate_random_data_dir,
    _make_multitask_config,
)


@pytest.fixture(autouse=True)
def _training_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def test_initialization_preserves_numbered_species() -> None:
    """A source script cannot reinterpret numbered atoms before opening the data."""
    model = se_a_water_model()
    write("source.pt", build(model))
    source = TrainingSource.load(init_model="source.pt")
    config = _make_config("unnamed", model)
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

    config = _make_config(WATER_TRAIN, model)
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
    config = _make_config(WATER_TRAIN, {"type_map": model["type_map"]})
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
        network = build(target).to(DEVICE)
        if name == "Default":
            with pytest.raises(ValueError, match=r"fitting_net.*RANDOM"):
                transfer_finetune_weights(source, network, target, rules["Default"])
        else:
            before = deepcopy(network.atomic_model.fitting_net.state_dict())
            transfer_finetune_weights(source, network, target, rules["Default"])
            torch.testing.assert_close(
                network.atomic_model.fitting_net.state_dict(), before
            )


def _network_parameters(model: torch.nn.Module) -> dict[str, str]:
    """Map each trainable network path to its checkpoint key across compositions."""
    return {
        name.replace(".atomic_model.models.0.", ".atomic_model."): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and (".descriptor." in name or ".fitting_net." in name)
    }


def _check_transfer(
    model: torch.nn.Module,
    source: dict,
    source_names: dict[str, str],
    *,
    random_target: dict | None = None,
) -> None:
    """Compare complete named parameter sets independently of calibrated buffers."""
    names = _network_parameters(model)
    assert names.keys() == source_names.keys()
    assert any(".descriptor." in name for name in names)
    assert any(".fitting_net." in name for name in names)
    if random_target is not None:
        fresh = TaskModels(build(deepcopy(random_target))).to(DEVICE)
        assert _network_parameters(fresh) == names
    distinct = False
    for name, target_key in names.items():
        actual = model.get_parameter(target_key)
        expected = source[source_names[name]].to(actual.device)
        if random_target is not None and ".fitting_net." in name:
            expected_initial = fresh.get_parameter(target_key)
            distinct |= not torch.equal(expected, expected_initial)
            expected = expected_initial
        torch.testing.assert_close(actual, expected, msg=target_key)
    if random_target is not None:
        assert distinct, (
            "The freshly initialized head must differ from the trained source."
        )


def _subsample_data(src_dir: str, dst_dir: str, nframes: int = 2) -> None:
    """Copy a data system, keeping only the first *nframes* frames."""
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
    set_dir = os.path.join(dst_dir, "set.000")
    for name in os.listdir(set_dir):
        if name.endswith(".npy"):
            arr = np.load(os.path.join(set_dir, name))
            np.save(os.path.join(set_dir, name), arr[:nframes])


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
    config = _make_config(data, source.model_params)
    config["model"]["descriptor"]["list"][1]["trainable_ln"] = False

    def predict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
        coord = torch.tensor(coords.reshape(2, 2, 3), device=DEVICE)
        types = torch.tensor([[0, 1], [0, 1]], device=DEVICE)
        result = forward_graph(model, coord, types)
        energy = result["energy"].detach()
        return {
            "energy_difference": energy[1] - energy[0],
            "force": result["force"].detach(),
            "virial": result["virial"].detach(),
        }

    reference, _ = source.restore_finetune_model("Default")
    expected = predict(reference.to(DEVICE))
    with closing(Trainer(*resolve_training(config, source))) as trainer:
        model = trainer.tasks["Default"].model
        # Residual calibration shifts both energies by the same constant.
        torch.testing.assert_close(predict(model), expected)
        trainer.run()
        updated = predict(model)
        assert not torch.allclose(updated["force"], expected["force"])
    restored = read("model.ckpt.pt").restore().eval()
    torch.testing.assert_close(predict(restored.to(DEVICE)), updated)

    # A deliberately changed cutoff uses the target's slot convention.
    config["model"]["descriptor"]["list"][1]["rcut"] = 4.25
    config["training"]["save_ckpt"] = "changed"
    target = build(config["model"]).to(DEVICE)
    target.load_state_dict(reference.state_dict())
    with closing(Trainer(*resolve_training(config, source))) as trainer:
        torch.testing.assert_close(
            predict(trainer.tasks["Default"].model), predict(target)
        )


class TestEnergyModelDPA1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data = cls.enterClassContext(tempfile.TemporaryDirectory())
        _subsample_data(WATER_TRAIN, data)
        cls.config = _make_config(data, se_a_water_model())
        cls.config["model"]["descriptor"] = {
            "type": "dpa1",
            "sel": 18,
            "rcut_smth": 0.5,
            "rcut": 3.0,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn": 4,
            "attn_layer": 2,
            "attn_dotr": True,
            "seed": 1,
        }

    def test_finetune_change_type(self) -> None:
        """Remapping the same source head preserves its predictions across targets."""
        data_types = self.config["model"]["type_map"]
        coordinates, type_ids, cells = water_inputs()
        box = torch.as_tensor(cells, dtype=torch.float64, device=DEVICE)
        coords = torch.as_tensor(coordinates, dtype=torch.float64, device=DEVICE)
        types = torch.as_tensor(type_ids, dtype=torch.int64, device=DEVICE)

        def predict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
            indices = torch.tensor(
                [model.get_type_map().index(name) for name in data_types], device=DEVICE
            )
            model.eval()
            return forward_graph(
                model, coords.clone().requires_grad_(True), indices[types], box=box
            )

        # The graph path uses unordered atomic additions on CUDA.
        tol = 1e-10 if DEVICE.type == "cpu" else 1e-5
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
                direct = build(deepcopy(source.model_params)).to(DEVICE)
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

    def test_init_model_without_pair_table_file(self) -> None:
        """Direct initialization reconstructs archived pair tables without the source file."""
        table = "water.table"
        shutil.copyfile(SYNTHETIC_THREE_TYPE_TABLE, table)
        config = deepcopy(self.config)
        config["model"].update(
            type_map=["O", "H", "B"],
            use_srtab="water.table",
            smin_alpha=0.1,
            sw_rmin=0.2,
            sw_rmax=1.0,
        )
        config["model"]["descriptor"]["attn_layer"] = 0
        resolved, _ = resolve_training(deepcopy(config))
        model = build(deepcopy(resolved["model"]))
        checkpoint = "water.pt"
        torch.save(
            {"model": TaskModels(model, resolved["model"]).state_dict()}, checkpoint
        )
        os.remove(table)

        for use_pretrain_script in (True, False):
            with self.subTest(use_pretrain_script=use_pretrain_script):
                source = TrainingSource.load(init_model=checkpoint)
                trainer = Trainer(
                    *resolve_training(
                        deepcopy(config),
                        source,
                        use_pretrain_script=use_pretrain_script,
                    ),
                    compute_neighbor_stats=False,
                )
                self.addCleanup(trainer.close)
                self.assertEqual(trainer.start_step, 0)
                restored = trainer.tasks["Default"].model.atomic_model.models[1]
                expected = model.atomic_model.models[1]
                torch.testing.assert_close(
                    restored.tab_info.cpu(), expected.tab_info.cpu(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    restored.tab_data.cpu(), expected.tab_data.cpu(), rtol=0, atol=0
                )
                result = trainer.train_step(trainer.tasks["Default"], 0)
                self.assertTrue(result.step_applied)


class TestFinetuneCLI(unittest.TestCase):
    """Transfer one pretrained checkpoint to independent target tasks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = WATER_TRAIN
        source = cls.enterClassContext(tempfile.TemporaryDirectory())
        with chdir(source):
            trainer = Trainer(*resolve_training(_make_config(cls.data_dir)))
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

        config = _make_config(self.data_dir)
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

        state = torch.load("model.ckpt.pt", map_location=DEVICE, weights_only=True)[
            "model"
        ]
        model = build(state["_extra_state"]["model_params"]).to(DEVICE)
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
        eye = torch.eye(3, dtype=left.case_embd.dtype, device=DEVICE)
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
            carbon = torch.tensor([[2]], device=DEVICE)
            result = forward_graph(
                model, model.get_out_bias().new_zeros((1, 1, 3)), carbon
            )
            assert result["energy"].item() == pytest.approx(-7.0)


def test_explicit_bridge_case_codes() -> None:
    """Each independent fitting owns its width and first code after a bridge."""
    config = _make_multitask_config(se_a_water_model()["descriptor"])
    branch = deepcopy(ZBL_CONFIG)
    branch["type_map"] = ["O", "H"]
    branch["fitting_net"]["dim_case_embd"] = 2
    explicit = expand_bridging_method(deepcopy(branch))
    explicit["models"].reverse()
    branch["fitting_net"]["dim_case_embd"] = 3
    config["model"] = {"model_dict": {"model_1": explicit, "model_2": branch}}
    with closing(Trainer(*resolve_training(deepcopy(config)))) as trainer:
        codes = [
            task.model.get_fitting_net().case_embd.tolist()
            for task in trainer.tasks.values()
        ]
        assert codes == [[1.0, 0.0], [1.0, 0.0, 0.0]]


@pytest.mark.parametrize("family", ["dpa4", "dpa4c"])
def test_compound_transfer_retains_child_element_rows(family: str) -> None:
    """A child can retain an element omitted by the parent and use its own order."""
    params = dpa4_model_config() if family == "dpa4" else dpa4c_model_config()
    params["type_map"] = ["Fe", "C", "U"]
    state = {}
    if family == "dpa4":
        params["descriptor"]["use_element_prior"] = True
    else:
        table = element_prior(params["type_map"], padding=True)[0]
        table[:-1] += 0.5
        state["atomic_model.descriptor.pair_film.periodic_prior"] = torch.as_tensor(
            table
        )
    model = build(restore_definition(params, state, prefix="")).to(DEVICE)
    prior = (
        "type_embedding.element_prior.prior_features"
        if family == "dpa4"
        else "pair_film.periodic_prior"
    )
    values = model.get_descriptor().get_buffer(prior)
    values[:-1].add_(0.25)
    coords = values.new_tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    types = torch.tensor([[0, 1, 1]], device=DEVICE)
    reference = forward_graph(model.eval(), coords.clone().requires_grad_(), types)
    composed = {
        "type": "linear_ener",
        "type_map": ["C", "Fe"],
        "weights": "sum",
        "models": [{"type_map": ["U", "Fe", "C"], "descriptor": {}}],
    }
    for target, rows, indices in (
        (composed, [2, 0, 1], 1 - types),
        ({"type_map": ["Fe", "C"]}, [0, 1], types),
    ):
        source = TrainingSource(
            "", "finetune", params, TaskModels(model, params).state_dict()
        )
        params, rules = get_finetune_rules(source, target, change_model_params=True)
        rule = rules["Default"]
        model = build(finetune_definition(source, params, rule)).to(DEVICE)
        transfer_finetune_weights(source, model, params, rule)
        if family == "dpa4c":
            rows.append(3)
        actual = model.get_descriptor().get_buffer(prior)
        torch.testing.assert_close(actual, values[rows], rtol=0, atol=0)
        prediction = forward_graph(
            model.eval(), coords.clone().requires_grad_(), indices
        )
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(prediction[key], reference[key])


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


class TestFinetuneComposition(unittest.TestCase):
    """Transfer weights across compatible changes in model composition."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = WATER_TRAIN

    def _transfer(
        self, original: dict, target: dict, branch: str | None = None
    ) -> Trainer:
        """Train one source and initialize a target with the requested composition."""
        initial = _make_config(self.data_dir, original)
        initial["training"]["save_ckpt"] = "source/model.ckpt"
        trainer = Trainer(*resolve_training(initial))
        trainer.run()
        source = TrainingSource.load(finetune_model="source/model.ckpt.pt")
        inputs = _make_config(self.data_dir, target)
        if branch == "RANDOM":
            # A force-only fit has no energy labels to remove a transferred offset.
            source.model_state["model.Default.atomic_model.out_bias"].fill_(7.0)
            inputs["loss"].update(start_pref_e=0.0, limit_pref_e=0.0)
        config, bindings = resolve_training(inputs, source, source_task=branch)
        tuned = Trainer(config, bindings)
        self.addCleanup(tuned.close)
        _check_transfer(
            tuned.wrapper,
            source.model_state,
            _network_parameters(trainer.wrapper),
            random_target=config["model"] if branch == "RANDOM" else None,
        )
        return tuned

    def test_finetune_permuted_child(self) -> None:
        """Keep the parent's bias order and the learned child's local type order."""
        plain = deepcopy(DPA2_CONFIG)
        plain["descriptor"]["seed"] = 1
        plain["descriptor"]["repinit"]["set_davg_zero"] = False
        composed = {
            "type": "linear_ener",
            "type_map": ["O", "H"],
            "models": [{**plain, "type_map": ["H", "O"]}],
        }
        model = build(plain).to(DEVICE).eval()
        model.atomic_model.descriptor.repinit.mean[1, :, 0] = 0.75
        bias = model.atomic_model.out_bias
        bias[0, :, 0] = bias.new_tensor([3.0, 5.0])
        coords = bias.new_tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
        types = torch.tensor([[0, 1, 1]], device=DEVICE)
        reference = forward_graph(model, coords.clone().requires_grad_(), types)

        # Cross both model boundaries and change a child's order in place.
        params = plain
        for target in (composed, {**composed, "models": [plain]}, plain):
            source = TrainingSource(
                path="",
                mode="finetune",
                model_params=params,
                model_state=TaskModels(model, model_params=params).state_dict(),
            )
            params, rules = get_finetune_rules(
                source, target, change_model_params=False
            )
            model = build(params).to(DEVICE).eval()
            transfer_finetune_weights(source, model, params, rules["Default"])
            torch.testing.assert_close(model.atomic_model.out_bias, bias)
            result = forward_graph(model, coords.clone().requires_grad_(), types)
            for key in ("energy", "force", "virial"):
                torch.testing.assert_close(result[key], reference[key])

    def test_finetune_pair_table_order(self) -> None:
        """The same replacement O-O table gives the same force in either order."""
        distance = np.linspace(0.0, 3.0, 13)
        energy = (distance - 3.0) ** 2
        values = np.column_stack((distance, energy, distance - 3.0, 2 * energy))

        def composition(names: list[str], columns: np.ndarray) -> dict:
            path = Path("-".join(names))
            np.savetxt(path, columns)
            table = {
                "type": "pairtab",
                "tab_file": str(path),
                "type_map": names,
                "rcut": 3.0,
                "sel": 6,
            }
            return {
                "type": "linear_ener",
                "type_map": ["O", "H"],
                "models": [deepcopy(DPA2_CONFIG), table],
            }

        params = composition(["O", "H"], values)
        original = build(params).to(DEVICE).eval()
        source = TrainingSource(
            "", "finetune", params, TaskModels(original, params).state_dict()
        )
        coord = original.get_out_bias().new_tensor([[[0, 0, 0], [1, 0, 0]]])
        types = torch.zeros((1, 2), dtype=torch.long, device=DEVICE)
        prior = forward_graph(original, coord, types)

        def transfer(target: dict) -> dict[str, torch.Tensor]:
            params, rules = get_finetune_rules(
                source, target, change_model_params=False
            )
            tuned = build(params).to(DEVICE).eval()
            transfer_finetune_weights(source, tuned, params, rules["Default"])
            return forward_graph(tuned, coord, types)

        # Only the O-O column changes. Each of the two terms has weight 1/2.
        values[:, 1] *= 3
        result = transfer(composition(["O", "H"], values))
        swapped = transfer(composition(["H", "O"], values[:, [0, 3, 2, 1]]))
        # Only the target table needs to cover the added species. Parent,
        # learned term and fixed table each use a different element order.
        extended = composition(["H", "B", "O"], values[:, [0, 3, 2, 2, 3, 2, 1]])
        extended["type_map"] = ["O", "H", "B"]
        extended["models"][0]["type_map"] = ["B", "H", "O"]
        expanded = transfer(extended)
        self.assertGreater((result["force"] - prior["force"]).abs().max().item(), 1.0)
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(result[key], swapped[key])
            torch.testing.assert_close(result[key], expanded[key])

    def test_finetune_reordered_bridge(self) -> None:
        """A learned child's exclusion applies to its own bias after reordering."""
        params = expand_bridging_method(deepcopy(ZBL_CONFIG))
        params["models"][0].update(pair_exclude_types=[[0, 1]], atom_exclude_types=[1])
        original = build(params).to(DEVICE).eval()
        self.assertIsNone(original.atomic_model.fused_decomposition())
        learned, analytical = original.atomic_model.models
        learned.out_bias.fill_(2.0)
        analytical.out_bias.fill_(1.0)
        source = TrainingSource(
            "", "finetune", params, TaskModels(original, params).state_dict()
        )
        target = deepcopy(params)
        target["models"].reverse()
        target["models"][1]["fitting_net"]["seed"] = 20
        target, rules = get_finetune_rules(source, target, change_model_params=False)
        model = build(target).to(DEVICE).eval()
        transfer_finetune_weights(source, model, target, rules["Default"])

        coords = learned.out_bias.new_tensor([[[0, 0, 0], [0, 3.5, 0], [1.2, 0, 0]]])
        types = torch.tensor([[0, 1, 0]], device=DEVICE)
        expected = forward_graph(original, coords, types)
        self.assertEqual(expected["atom_energy"][0, 1, 0].item(), 1.0)
        self.assertGreater(expected["force"].abs().max().item(), 1e-8)
        actual = forward_graph(model, coords, types)
        for key in ("atom_energy", "energy", "force", "virial"):
            torch.testing.assert_close(actual[key], expected[key])

    def _finetune_across_bridging(
        self,
        source_bridged: bool,
        source_task: str | None = None,
    ) -> None:
        """Transfer the learned networks and preserve the target contact policy."""
        plain = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 8,
                "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "seed": 1},
            "data_stat_nbatch": 1,
        }
        bridged = {**deepcopy(plain), "bridging_method": "zbl"}
        source, target = (bridged, plain) if source_bridged else (plain, bridged)
        tuned = self._transfer(source, target, source_task)
        ft_state = tuned.wrapper.state_dict()
        if source_task == "RANDOM":
            self.assertFalse(
                bool(ft_state["model.Default.atomic_model.out_bias"].any())
            )
        edges = [key for key in ft_state if key.endswith(".contact_clamp.edges")]
        records = [key for key in ft_state if key.endswith(".contact_clamp.contacts")]
        # Only a bridged target has a clamp, and a plain source recorded
        # no edges for it to inherit.
        self.assertEqual(len(edges), 0 if source_bridged else 1)
        for key in edges:
            torch.testing.assert_close(
                ft_state[key],
                torch.as_tensor(
                    ContactClamp.initial_edges(["O", "H"]),
                    dtype=ft_state[key].dtype,
                    device=ft_state[key].device,
                ),
                msg=f"{key} should start from the covalent bond lengths",
            )
        self.assertEqual(len(records), len(edges))
        for key in records:
            self.assertTrue(torch.isinf(ft_state[key]).all(), key)

    def test_finetune_plain_into_bridged(self) -> None:
        """A plain DPA4C checkpoint fine-tunes into its ZBL-bridged composition."""
        self._finetune_across_bridging(source_bridged=False)

    def test_finetune_bridged_into_plain(self) -> None:
        """A ZBL-bridged DPA4C checkpoint fine-tunes into the plain model."""
        self._finetune_across_bridging(source_bridged=True)

    def test_finetune_random_fitting_into_bridged(self) -> None:
        """A RANDOM fitting of a bridged target takes the plain descriptor."""
        self._finetune_across_bridging(source_bridged=False, source_task="RANDOM")

    @staticmethod
    def _long_range_model() -> dict:
        return {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 4,
                "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "seed": 1},
            "data_stat_nbatch": 1,
            "long_range": {
                "type": "latent_charge",
                "charge_net": {"neuron": [8], "seed": 1},
                "kernel": {"type": "les", "alpha": 1.0},
                "charge_constraint": {"source": "neutral"},
                "periodic": True,
                "k_grid_mode": "fixed",
            },
        }

    def test_shared_long_range_statistics(self) -> None:
        """Share learned readouts and keep each task's case and reciprocal grid."""
        from deepmd.dpmodel.neighbor.graph import (
            k_grid_bounds_of_cells,
        )

        target = self._long_range_model()
        target["long_range"]["kernel"]["alpha"] = 0.25
        data_dir = self.data_dir
        boxes = np.load(os.path.join(data_dir, "set.000", "box.npy"))
        config = _make_multitask_config(target["descriptor"], data_dir=data_dir)
        config["training"]["model_prob"] = {"model_1": 0.25, "model_2": 0.75}
        model = config["model"]
        model["shared_dict"]["readout"] = target["long_range"]
        for key, value in (("model_1", 2.0), ("model_2", 6.0)):
            task = model["model_dict"][key]
            task["long_range"] = "readout"
            task["fitting_net"].update(
                numb_fparam=1, default_fparam=[value], dim_case_embd=2
            )
        normalized, _ = resolve_training(deepcopy(config))

        # The first task adds a long-range module to an inherited local head.
        # A trained module from the second task must take priority over it.
        for mode, replace_kernel in (
            ("fixed", False),
            ("ragged", False),
            (None, False),
            ("fixed", True),
        ):
            with self.subTest(pretrained_grid=mode, replace_kernel=replace_kernel):
                params = deepcopy(normalized["model"]["model_dict"])
                if replace_kernel:
                    params["model_1"]["long_range"]["kernel"] = {"type": "sog"}
                else:
                    del params["model_1"]["long_range"]
                if mode is None:
                    del params["model_2"]["long_range"]
                else:
                    params["model_2"]["long_range"]["k_grid_mode"] = mode
                models = {key: build(deepcopy(p)) for key, p in params.items()}
                models["model_1"].set_case_embd(1)
                models["model_2"].set_case_embd(0)
                readout = models["model_2"].atomic_model.long_range
                if readout is not None:
                    readout.charge_net.fparam_avg.fill_(17.0)
                    if mode == "fixed":
                        readout.k_grid_bounds.fill_(23)
                    with torch.no_grad():
                        readout.kernel.log_alpha.zero_()
                        next(readout.charge_net.nets.parameters()).fill_(1.2)
                state = TaskModels(models, {"model_dict": params})

                def transfer() -> Trainer:
                    source = TrainingSource(
                        "", "finetune", state.model_params, state.state_dict()
                    )
                    return Trainer(*resolve_training(config, source))

                if replace_kernel:
                    # Replacing a kernel preserves the charge network. Two
                    # inherited networks must also agree on normalization.
                    charge = models["model_1"].atomic_model.long_range.charge_net
                    charge.nets.load_state_dict(readout.charge_net.nets.state_dict())
                    with self.assertRaisesRegex(ValueError, "charge_net.fparam_avg"):
                        transfer()
                    charge.fparam_avg.copy_(readout.charge_net.fparam_avg)
                trainer = transfer()
                self.addCleanup(trainer.close)
                left, right = (
                    task.model.atomic_model.long_range
                    for task in trainer.tasks.values()
                )
                for name, parameter in left.named_parameters():
                    self.assertIs(right.get_parameter(name), parameter)
                self.assertIs(left.charge_net.fparam_avg, right.charge_net.fparam_avg)
                left.eval()
                self.assertTrue(right.kernel.training)
                self.assertIsNot(left.k_grid_bounds, right.k_grid_bounds)
                avg = left.charge_net.fparam_avg
                expected = 17.0 if readout is not None else 5.0
                torch.testing.assert_close(avg, avg.new_tensor([expected]))
                cutoff = left.kernel.kspace_cutoff(left.kspace_tolerance)
                bounds = k_grid_bounds_of_cells(boxes, cutoff).max(axis=0)
                torch.testing.assert_close(
                    left.k_grid_bounds, left.k_grid_bounds.new_tensor(bounds)
                )
                torch.testing.assert_close(
                    right.k_grid_bounds,
                    readout.k_grid_bounds if mode == "fixed" else left.k_grid_bounds,
                )
                for key, task in trainer.tasks.items():
                    torch.testing.assert_close(
                        task.model.atomic_model.long_range.charge_net.case_embd,
                        models[key].get_fitting_net().case_embd,
                    )
                if readout is not None:
                    torch.testing.assert_close(
                        left.kernel.log_alpha, readout.kernel.log_alpha
                    )
                    torch.testing.assert_close(
                        left.charge_net.nets.state_dict(),
                        readout.charge_net.nets.state_dict(),
                    )

    @pytest.mark.usefixtures("deterministic_reductions")
    def test_new_parent_element_defers_grid_until_kernel_transfer(self) -> None:
        """Recover the full reciprocal sum when the transferred cutoff is larger."""
        from deepmd.dpmodel.neighbor.graph import (
            k_grid_bounds_of_cells,
        )

        _generate_random_data_dir("data", [0, 1, 1, 0, 1, 1, 0, 2], nframes=2, seed=1)
        child = self._long_range_model()
        child["type_map"] = ["O", "H", "C"]
        child["long_range"]["k_grid_mode"] = "ragged"
        params = {
            "type": "linear_ener",
            "type_map": ["O", "H"],
            "weights": "sum",
            "models": [child],
        }
        state = TaskModels(build(deepcopy(params)), params)
        source = TrainingSource("", "finetune", params, state.state_dict())
        target = deepcopy(params)
        target["type_map"] = child["type_map"]
        interaction = target["models"][0]["long_range"]
        interaction["kernel"]["alpha"] = 0.25
        sample = Path("data/set.000")
        coords = torch.as_tensor(np.load(sample / "coord.npy"), device=DEVICE)
        types = torch.as_tensor(np.loadtxt("data/type.raw", dtype=int), device=DEVICE)
        box = torch.as_tensor(np.load(sample / "box.npy"), device=DEVICE)
        results = []
        for mode in ("ragged", "fixed"):
            interaction["k_grid_mode"] = mode
            config = _make_config("data", target)
            with closing(Trainer(*resolve_training(config, source))) as trainer:
                model = trainer.tasks["Default"].model.eval()
                if mode == "fixed":
                    readout = model.atomic_model.models[0].long_range
                    cutoff = readout.kernel.kspace_cutoff(readout.kspace_tolerance)
                    expected = k_grid_bounds_of_cells(box.cpu().numpy(), cutoff)
                    np.testing.assert_array_equal(
                        readout.k_grid_bounds.cpu().numpy(), expected.max(axis=0)
                    )
                results.append(
                    forward_graph(
                        model, coords.reshape(2, -1, 3), types.expand(2, -1), box
                    )
                )
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(results[0][key], results[1][key])

    def test_finetune_short_range_into_long_range(self) -> None:
        """A checkpoint without a long-range module fine-tunes into one with it.

        The descriptor and the fitting net come from the checkpoint, while the
        new periodic module starts from its initialization and takes the
        input statistics of the fine-tuning data, here the bounds of its fixed
        k grid, before the bias adjustment evaluates the complete model.
        """
        target = self._long_range_model()
        plain = deepcopy(target)
        del plain["long_range"]
        trainer = self._transfer(plain, target)
        long_range = trainer.tasks["Default"].model.atomic_model.long_range
        self.assertTrue(torch.all(long_range.k_grid_bounds > 0))
        trainer.run()

    def test_finetune_replaces_kernel_without_recalibrating_charges(self) -> None:
        """A kernel change sizes its own grid while retaining the charge mapping."""
        from deepmd.dpmodel.neighbor.graph import (
            k_grid_bounds_of_cells,
        )

        params = self._long_range_model()
        params["fitting_net"].update(
            dim_case_embd=2, numb_fparam=1, default_fparam=[5.0]
        )
        model = build(deepcopy(params))
        model.set_case_embd(1)
        original = model.atomic_model.long_range
        original.charge_net.set_case_embd(0)
        original.charge_net.fparam_avg.fill_(17.0)
        with torch.no_grad():
            next(original.charge_net.nets.parameters()).add_(0.25)
        original.k_grid_bounds.fill_(23)
        source = TrainingSource(
            "", "finetune", params, TaskModels(model, params).state_dict()
        )
        target = deepcopy(params)
        target["long_range"]["kernel"] = {"type": "sog", "n_gaussian": 3}
        config = _make_config(self.data_dir, target)
        with pytest.raises(ValueError, match=r"long_range\.kernel\.type.*sog.*les"):
            resolve_training(config, source, use_pretrain_script=True)
        with closing(Trainer(*resolve_training(config, source))) as trainer:
            readout = trainer.tasks["Default"].model.atomic_model.long_range
            torch.testing.assert_close(
                readout.charge_net.state_dict(), original.charge_net.state_dict()
            )
            cells = np.load(os.path.join(self.data_dir, "set.000", "box.npy"))
            cutoff = readout.kernel.kspace_cutoff(readout.kspace_tolerance)
            bounds = k_grid_bounds_of_cells(cells, cutoff).max(axis=0)
            np.testing.assert_array_equal(readout.k_grid_bounds.cpu().numpy(), bounds)

    def test_finetune_shared_charge_inputs(self) -> None:
        """Shared charges retain the target conditions and distinct task inputs."""
        params = self._long_range_model()
        params["long_range"]["kernel"]["alpha"] = 0.25
        params["long_range"]["k_grid_bounds"] = [8, 9, 10]
        params["fitting_net"].update(
            dim_case_embd=2, numb_fparam=1, default_fparam=[5.0]
        )
        model = build(deepcopy(params))
        source = TrainingSource(
            "", "finetune", params, TaskModels(model, params).state_dict()
        )
        config = _make_multitask_config(params["descriptor"])
        config["model"]["shared_dict"]["charges"] = {
            **params["long_range"],
            "k_grid_bounds": [11, 12, 13],
        }
        for name, head, value in (
            ("model_1", "Default", 1.0),
            ("model_2", "RANDOM", 2.0),
        ):
            task = config["model"]["model_dict"][name]
            task["long_range"] = "charges"
            task["finetune_head"] = head
            task["fitting_net"] = {**params["fitting_net"], "default_fparam": [value]}
        with closing(Trainer(*resolve_training(config, source))) as trainer:
            left, right = (task.model.atomic_model for task in trainer.tasks.values())
            self.assertIs(
                left.long_range.kernel.log_alpha, right.long_range.kernel.log_alpha
            )
            for atom, value in ((left, 1.0), (right, 2.0)):
                self.assertEqual(atom.long_range.k_grid_bounds.tolist(), [11, 12, 13])
                for net in (atom.fitting_net, atom.long_range.charge_net):
                    self.assertEqual(net.default_fparam_tensor.tolist(), [value])
            # The inherited charge network already uses the zero code.
            self.assertEqual(left.long_range.charge_net.case_embd.tolist(), [0, 0])
            self.assertEqual(right.long_range.charge_net.case_embd.tolist(), [1, 0])

    def test_frozen_descriptor_contact_clamp_policy(self) -> None:
        """Restart preserves the recorded policy of branch-local contact clamps."""
        descriptor = {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "trainable": False,
            "seed": 1,
        }
        config = _make_multitask_config(
            descriptor, data_dir=self.data_dir, numb_steps=2
        )
        config["training"].update(seed=7, save_freq=1)
        for task in config["training"]["data_dict"].values():
            task["training_data"]["batch_size"] = 3
        for branch in config["model"]["model_dict"].values():
            branch["bridging_method"] = "zbl"

        def raise_clamp(model: torch.nn.Module) -> torch.nn.Module:
            clamp = model.get_descriptor().contact_clamp
            with torch.no_grad():
                clamp.start[:2, :2] = 10.0
                clamp.edges[:2, :2] = 10.0
            return clamp

        # Fresh training with a frozen descriptor freezes branch-local contacts.
        initial = Trainer(*resolve_training(deepcopy(config)))
        self.addCleanup(initial.close)
        desc_before = {
            name: param.detach().clone()
            for name, param in initial.tasks["model_1"]
            .model.get_descriptor()
            .named_parameters()
        }
        clamps = [raise_clamp(task.model) for task in initial.tasks.values()]
        self.assertIsNot(clamps[0], clamps[1])
        self.assertTrue(all(clamp.frozen for clamp in clamps))
        self.assertTrue(initial.wrapper.train_infos["freeze_descriptor_contacts"])
        for step, key in enumerate(("model_1", "model_2")):
            self.assertTrue(initial.train_step(initial.tasks[key], step).step_applied)
        for clamp in clamps:
            self.assertTrue(torch.isinf(clamp.contacts).all())
            torch.testing.assert_close(
                clamp.edges[:2, :2],
                torch.full(
                    (2, 2), 10.0, dtype=clamp.edges.dtype, device=clamp.edges.device
                ),
            )
        for name, before in desc_before.items():
            param = initial.tasks["model_1"].model.get_descriptor().get_parameter(name)
            self.assertFalse(param.requires_grad)
            torch.testing.assert_close(param, before, rtol=0, atol=0)
        initial.save_checkpoint(2)

        # Restart with the recorded freeze policy keeps contacts frozen.
        recorded = Trainer(
            *resolve_training(
                deepcopy(config), TrainingSource.load(restart_model="model.ckpt-2.pt")
            )
        )
        self.addCleanup(recorded.close)
        for task in recorded.tasks.values():
            clamp = raise_clamp(task.model)
            self.assertTrue(clamp.frozen)
            self.assertTrue(recorded.train_step(task, 2).step_applied)
            self.assertTrue(torch.isinf(clamp.contacts).all())

        saved = torch.load("model.ckpt-2.pt", map_location="cpu", weights_only=True)
        info = saved["model"]["_extra_state"]["train_infos"]
        info.pop("freeze_descriptor_contacts")
        torch.save(saved, "missing_policy.pt")
        source = TrainingSource.load(restart_model="missing_policy.pt")
        with self.assertRaisesRegex(ValueError, "freeze_descriptor_contacts"):
            Trainer(*resolve_training(deepcopy(config), source))

        # An explicit observation policy remains independent of parameter updates.
        info["freeze_descriptor_contacts"] = False
        torch.save(saved, "legacy_contacts.pt")
        legacy = Trainer(
            *resolve_training(
                deepcopy(config),
                TrainingSource.load(restart_model="legacy_contacts.pt"),
            )
        )
        self.addCleanup(legacy.close)
        self.assertFalse(legacy.wrapper.train_infos["freeze_descriptor_contacts"])
        for task in legacy.tasks.values():
            clamp = raise_clamp(task.model)
            self.assertFalse(clamp.frozen)
            self.assertTrue(legacy.train_step(task, 2).step_applied)
            self.assertTrue(torch.isfinite(clamp.contacts[0, 1]).all())
            self.assertLess(clamp.edges[0, 1].item(), 10.0)
        for name, before in desc_before.items():
            param = legacy.tasks["model_1"].model.get_descriptor().get_parameter(name)
            self.assertFalse(param.requires_grad)
            torch.testing.assert_close(param, before, rtol=0, atol=0)
