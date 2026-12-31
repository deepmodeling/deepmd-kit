# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model transfer and fine-tuning from checkpoints and exported artifacts."""

import json
import os
import shutil
import tempfile
import unittest
from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.config.bridging import (
    expand_bridging_method,
)
from deepmd.dpmodel.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.runtime.env import (
    DEVICE,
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
from deepmd.train.run import (
    Trainer,
)
from deepmd.train.workflow import (
    get_trainer,
    resolve_training,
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
from ....cases.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
    WATER_TRAIN,
)
from ....cases.training.config import (
    water_model,
)
from ....cases.training.finetune import (
    _make_config,
)
from ....cases.training.multitask import (
    _make_multitask_config,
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
        fresh = ModelState(get_model(deepcopy(random_target))).to(DEVICE)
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


class TestEnergyModelDPA1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.mkdtemp(prefix="dp_ft_dpa1_data_")
        _subsample_data(WATER_TRAIN, cls._tmpdir)
        cls.config = _make_config(cls._tmpdir)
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

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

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
            return model(coords.clone().requires_grad_(True), indices[types], box=box)

        # The graph path uses unordered atomic additions on CUDA.
        tol = 1e-10 if DEVICE.type == "cpu" else 1e-5
        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_type_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        config = deepcopy(self.config)
        config["training"]["save_ckpt"] = "source/model.ckpt"
        config["model"]["type_map"] = ["O", "H", "B"]
        config["model"]["descriptor"]["exclude_types"] = [[0, 0], [2, 2]]
        trainer = get_trainer(*resolve_training(config))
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
            tuned = get_trainer(
                *resolve_training(config, source, use_pretrain_script=True)
            )
            self.addCleanup(tuned.close)
            task = tuned.tasks["Default"]
            target = task.model
            with self.subTest(task=key):
                self.assertEqual(target.get_type_map(), names)
                # A direct type change preserves the energy. Fine-tuning
                # adjusts only its per-element constant for the target data.
                direct = get_model(deepcopy(source.model_params)).to(DEVICE)
                ModelState(direct).load_state_dict(source.model_state)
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
        workdir = tempfile.TemporaryDirectory(prefix="dp_init_table_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        table = os.path.join(workdir.name, "water.table")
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
        model = get_model(deepcopy(resolved["model"]))
        checkpoint = os.path.join(workdir.name, "water.pt")
        torch.save(
            {"model": ModelState(model, resolved["model"]).state_dict()}, checkpoint
        )
        os.remove(table)

        for use_pretrain_script in (True, False):
            with self.subTest(use_pretrain_script=use_pretrain_script):
                source = TrainingSource.load(init_model=checkpoint)
                trainer = get_trainer(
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
    """Fine-tune checkpoints and exports of the same source model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = WATER_TRAIN
        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_source_")
        cls.addClassCleanup(workdir.cleanup)
        previous = os.getcwd()
        os.chdir(workdir.name)
        try:
            trainer = get_trainer(*resolve_training(_make_config(cls.data_dir)))
            trainer.run()
            cls.source_names = _network_parameters(trainer.wrapper)
            cls.checkpoint = os.path.join(workdir.name, "model.ckpt.pt")
            assert os.path.isfile(cls.checkpoint), "Pretrained checkpoint not found"
        finally:
            os.chdir(previous)

    def _check_finetune_artifact(self, suffix: str) -> None:
        """Verify transfer from the requested checkpoint or deployment format."""
        from deepmd.export.checkpoint import (
            export_checkpoint,
        )

        tmpdir = tempfile.mkdtemp(prefix="dp_ft_cli_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            checkpoint = self.checkpoint
            pretrained = torch.load(checkpoint, map_location="cpu", weights_only=True)[
                "model"
            ]
            artifact = checkpoint
            if suffix != ".pt":
                artifact = os.path.join(tmpdir, "pretrained" + suffix)
                export_checkpoint(model=checkpoint, output=artifact)
            self.assertTrue(os.path.exists(artifact))

            # Both deployment formats use the same inheritance rules.
            self._run_finetune_cli(artifact, pretrained, use_pretrain_script=False)
            if suffix == ".pt":
                os.mkdir("inherit")
                os.chdir("inherit")
                self._run_finetune_cli(artifact, pretrained, use_pretrain_script=True)
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def _run_finetune_cli(
        self,
        artifact: str,
        pretrained: dict,
        use_pretrain_script: bool,
        *,
        random: bool = False,
    ) -> None:
        """Fine-tune in an isolated output directory and verify the chosen policy."""
        from deepmd.cli.main import (
            main,
        )

        config = _make_config(self.data_dir)
        if use_pretrain_script:
            config["model"]["descriptor"]["neuron"] = [4, 8]
        else:
            config["learning_rate"]["start_lr"] = 1e-30
            config["learning_rate"]["stop_lr"] = 1e-30
        with open("finetune_input.json", "w") as handle:
            json.dump(config, handle)
        if not use_pretrain_script and artifact.endswith((".pte", ".pt2")):
            with self.assertRaisesRegex(ValueError, "restart"):
                main(["train", "finetune_input.json", "--restart", artifact])
        flags = ["train", "finetune_input.json", "--finetune", artifact]
        if use_pretrain_script:
            flags.append("--use-pretrain-script")
        if random:
            flags.extend(["--task", "RANDOM"])
        main([*flags, "--skip-neighbor-stat"])

        state = torch.load("model.ckpt.pt", map_location=DEVICE, weights_only=True)[
            "model"
        ]
        model = get_model(state["_extra_state"]["model_params"]).to(DEVICE)
        wrapper = ModelState(model)
        wrapper.load_state_dict(state, strict=True)
        self.assertEqual(tuple(model.get_out_bias().shape), (1, 2, 1))
        if use_pretrain_script:
            with open("out.json") as handle:
                output_config = json.load(handle)
            self.assertEqual(
                output_config["model"]["descriptor"]["neuron"],
                pretrained["_extra_state"]["model_params"]["descriptor"]["neuron"],
            )
        else:
            _check_transfer(
                wrapper,
                pretrained,
                self.source_names,
                random_target=config["model"] if random else None,
            )

    def test_finetune_cli(self) -> None:
        """Fine-tune a checkpoint with explicit or pretrained model configuration."""
        self._check_finetune_artifact(".pt")

    def test_finetune_from_pte(self) -> None:
        """Fine-tune a .pte artifact and reject a restart from that artifact."""
        self._check_finetune_artifact(".pte")

    def test_finetune_from_pt2(self) -> None:
        """Fine-tune a .pt2 artifact and reject a restart from that artifact."""
        self._check_finetune_artifact(".pt2")

    def test_finetune_shared_random_fitting(self) -> None:
        """Fresh tasks share trained weights and receive unoccupied case codes."""
        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_shared_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        descriptor = water_model()["descriptor"]
        config = _make_multitask_config(descriptor, share_fitting=True)
        config["model"]["shared_dict"]["my_fitting"]["dim_case_embd"] = 3
        config["model"]["model_dict"]["model_1"]["finetune_head"] = "RANDOM"

        def finetune(checkpoint: str) -> Trainer:
            source = TrainingSource.load(finetune_model=checkpoint)
            trainer = get_trainer(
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
        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_random_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        source = TrainingSource.load(finetune_model=self.checkpoint)
        self._run_finetune_cli(
            self.checkpoint, source.model_state, use_pretrain_script=False, random=True
        )


def test_finetune_new_element_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An inherited head keeps its known offsets and takes new rows from its target."""
    monkeypatch.chdir(tmp_path)
    params = water_model()
    params["descriptor"] = {**descriptor_dpa3, "precision": "float64", "seed": 1}
    original = get_model(params)
    bias = original.get_out_bias()
    bias[0, :, 0] = bias.new_tensor([3.0, 4.0])
    saved = ModelState({"model_1": original}, {"model_dict": {"model_1": params}})
    source = TrainingSource("", "finetune", saved.model_params, saved.state_dict())
    config = _make_multitask_config(params["descriptor"])
    config["model"]["shared_dict"]["my_type_map"] = ["H", "O", "C"]
    config["model"]["preset_out_bias"] = {"energy": [1.0, -2.0, -7.0]}
    for task in config["model"]["model_dict"].values():
        task["fitting_net"]["vacuum_ref"] = True
    with closing(get_trainer(*resolve_training(config, source))) as trainer:
        for key, expected in (("model_1", [4, 3, -7]), ("model_2", [1, -2, -7])):
            model = trainer.tasks[key].model
            assert model.get_out_bias().flatten().tolist() == expected
            carbon = torch.tensor([[2]], device=DEVICE)
            result = model(model.get_out_bias().new_zeros((1, 1, 3)), carbon)
            assert result["energy"].item() == pytest.approx(-7.0)


def test_explicit_bridge_case_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An analytical term before the network cannot hide its task code."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(water_model()["descriptor"])
    branch = deepcopy(ZBL_CONFIG)
    branch["type_map"] = ["O", "H"]
    branch["fitting_net"]["dim_case_embd"] = 2
    explicit = expand_bridging_method(deepcopy(branch))
    explicit["models"].reverse()
    config["model"] = {"model_dict": {"model_1": explicit, "model_2": branch}}
    with closing(get_trainer(*resolve_training(deepcopy(config)))) as trainer:
        codes = [
            task.model.get_fitting_net().case_embd.tolist()
            for task in trainer.tasks.values()
        ]
        assert codes == [[1.0, 0.0], [0.0, 1.0]]

    branch["fitting_net"]["dim_case_embd"] = 3
    with pytest.raises(
        ValueError, match=r"fitting_net\.dim_case_embd.*model_1.*2.*model_2.*3"
    ):
        get_trainer(*resolve_training(config))


class TestFinetuneComposition(unittest.TestCase):
    """Transfer weights across compatible changes in model composition."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = WATER_TRAIN

    def _transfer(self, original: dict, target: dict, branch: str = "") -> Trainer:
        """Train one source and initialize a target with the requested composition."""
        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_composition_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        initial = _make_config(self.data_dir, original)
        initial["training"]["save_ckpt"] = "source/model.ckpt"
        trainer = get_trainer(*resolve_training(initial))
        trainer.run()
        source = TrainingSource.load(finetune_model="source/model.ckpt.pt")
        config, bindings = resolve_training(
            _make_config(self.data_dir, target), source, model_branch=branch
        )
        tuned = get_trainer(config, bindings)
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
        model = get_model(plain).to(DEVICE).eval()
        model.atomic_model.descriptor.repinit["davg"][1, :, 0] = 0.75
        bias = model.atomic_model.out_bias
        bias[0, :, 0] = bias.new_tensor([3.0, 5.0])
        coords = bias.new_tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
        types = torch.tensor([[0, 1, 1]], device=DEVICE)
        reference = model(coords.clone().requires_grad_(), types)

        # Cross both model boundaries and change a child's order in place.
        params = plain
        for target in (composed, {**composed, "models": [plain]}, plain):
            source = TrainingSource(
                path="",
                mode="finetune",
                model_params=params,
                model_state=ModelState(model, model_params=params).state_dict(),
            )
            params, rules = get_finetune_rules(
                source, target, change_model_params=False
            )
            model = get_model(params).to(DEVICE).eval()
            transfer_finetune_weights(source, model, params, rules["Default"])
            torch.testing.assert_close(model.atomic_model.out_bias, bias)
            result = model(coords.clone().requires_grad_(), types)
            for key in ("energy", "force", "virial"):
                torch.testing.assert_close(result[key], reference[key])

    def test_finetune_pair_table_order(self) -> None:
        """The same replacement O-O table gives the same force in either order."""
        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        distance = np.linspace(0.0, 3.0, 13)
        energy = (distance - 3.0) ** 2
        values = np.column_stack((distance, energy, distance - 3.0, 2 * energy))

        def composition(names: list[str], columns: np.ndarray) -> dict:
            path = Path(workdir.name) / "-".join(names)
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
        original = get_model(params).to(DEVICE).eval()
        source = TrainingSource(
            "", "finetune", params, ModelState(original, params).state_dict()
        )
        coord = original.get_out_bias().new_tensor([[[0, 0, 0], [1, 0, 0]]])
        types = torch.zeros((1, 2), dtype=torch.long, device=DEVICE)
        prior = original(coord, types)

        def transfer(target: dict) -> dict[str, torch.Tensor]:
            params, rules = get_finetune_rules(
                source, target, change_model_params=False
            )
            tuned = get_model(params).to(DEVICE).eval()
            transfer_finetune_weights(source, tuned, params, rules["Default"])
            return tuned(coord, types)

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
        original = get_model(params).to(DEVICE).eval()
        self.assertIsNone(original.atomic_model.fused_decomposition())
        learned, analytical = original.atomic_model.models
        learned.out_bias.fill_(2.0)
        analytical.out_bias.fill_(1.0)
        source = TrainingSource(
            "", "finetune", params, ModelState(original, params).state_dict()
        )
        target = deepcopy(params)
        target["models"].reverse()
        target["models"][1]["fitting_net"]["seed"] = 20
        target, rules = get_finetune_rules(source, target, change_model_params=False)
        model = get_model(target).to(DEVICE).eval()
        transfer_finetune_weights(source, model, target, rules["Default"])

        coords = learned.out_bias.new_tensor([[[0, 0, 0], [0, 3.5, 0], [1.2, 0, 0]]])
        types = torch.tensor([[0, 1, 0]], device=DEVICE)
        expected = original(coords, types)
        self.assertEqual(expected["atom_energy"][0, 1, 0].item(), 1.0)
        self.assertGreater(expected["force"].abs().max().item(), 1e-8)
        actual = model(coords, types)
        for key in ("atom_energy", "energy", "force", "virial"):
            torch.testing.assert_close(actual[key], expected[key])

    def _finetune_across_bridging(
        self,
        source_bridged: bool,
        model_branch: str = "",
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
        tuned = self._transfer(source, target, model_branch)
        ft_state = tuned.wrapper.state_dict()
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
        self._finetune_across_bridging(source_bridged=False, model_branch="RANDOM")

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

        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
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
        for mode in ("fixed", "ragged", None):
            with self.subTest(pretrained_grid=mode):
                params = deepcopy(normalized["model"]["model_dict"])
                del params["model_1"]["long_range"]
                if mode is None:
                    del params["model_2"]["long_range"]
                else:
                    params["model_2"]["long_range"]["k_grid_mode"] = mode
                models = {key: get_model(deepcopy(p)) for key, p in params.items()}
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
                state = ModelState(models, {"model_dict": params})
                source = TrainingSource(
                    path="",
                    mode="finetune",
                    model_params=state.model_params,
                    model_state=state.state_dict(),
                )
                trainer = get_trainer(*resolve_training(deepcopy(config), source))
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

    def test_finetune_shared_charge_inputs(self) -> None:
        """Shared charges retain the target conditions and distinct task inputs."""
        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        params = self._long_range_model()
        params["long_range"]["kernel"]["alpha"] = 0.25
        params["long_range"]["k_grid_bounds"] = [8, 9, 10]
        params["fitting_net"].update(
            dim_case_embd=2, numb_fparam=1, default_fparam=[5.0]
        )
        model = get_model(deepcopy(params))
        source = TrainingSource(
            "", "finetune", params, ModelState(model, params).state_dict()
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
        with closing(get_trainer(*resolve_training(config, source))) as trainer:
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
        """A frozen descriptor freezes branch-local contact clamps unless a legacy restart omits the policy."""
        workdir = tempfile.TemporaryDirectory(prefix="dp_frozen_contacts_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)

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
        initial = get_trainer(*resolve_training(deepcopy(config)))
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
        recorded = get_trainer(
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

        # A legacy checkpoint lacking freeze_descriptor_contacts keeps observing batches.
        saved = torch.load("model.ckpt-2.pt", map_location="cpu", weights_only=True)
        saved["model"]["_extra_state"]["train_infos"].pop("freeze_descriptor_contacts")
        torch.save(saved, "legacy_contacts.pt")
        legacy = get_trainer(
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
