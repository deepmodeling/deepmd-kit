# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task-specific and shared fitting heads, restart, transfer and gradient parity."""

import os
import shutil
import tempfile
import unittest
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

import deepmd.data.random as dp_random
from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.config.multi_task import (
    preprocess_shared_params,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.paths import (
    process_systems,
)
from deepmd.data.samples import (
    make_stat_input,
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

from ...cases.paths import (
    WATER_DATA,
)
from ...cases.training.multitask import (
    _descriptor_dpa3,
    _descriptor_se_e2_a,
    _generate_random_data_dir,
    _make_multitask_config,
)
from ..execution.programs.compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
    assert_compiled_training_matches_eager,
)

_energy_data_requirement = [
    DataRequirementItem("energy", ndof=1, atomic=False, must=False, high_prec=True),
    DataRequirementItem("force", ndof=3, atomic=True, must=False, high_prec=False),
    DataRequirementItem("virial", ndof=9, atomic=False, must=False, high_prec=False),
]


_descriptor_dpa1 = {
    "type": "se_atten",
    "sel": 18,
    "rcut_smth": 0.5,
    "rcut": 3.0,
    "neuron": [8, 16],
    "axis_neuron": 4,
    "attn": 16,
    "attn_layer": 2,
    "attn_dotr": True,
    "attn_mask": False,
    "set_davg_zero": True,
    "type_one_side": True,
    "seed": 1,
}

_descriptor_dpa2 = {
    "type": "dpa2",
    "repinit": {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "nsel": 18,
        "neuron": [2, 4, 8],
        "axis_neuron": 4,
        "activation_function": "tanh",
    },
    "repformer": {
        "rcut": 3.0,
        "rcut_smth": 0.5,
        "nsel": 12,
        "nlayers": 2,
        "g1_dim": 8,
        "g2_dim": 5,
        "attn2_hidden": 3,
        "attn2_nhead": 1,
        "attn1_hidden": 5,
        "attn1_nhead": 1,
        "axis_neuron": 4,
        "update_h2": False,
        "update_g1_has_conv": True,
        "update_g1_has_grrg": True,
        "update_g1_has_drrd": True,
        "update_g1_has_attn": True,
        "update_g2_has_g1g1": True,
        "update_g2_has_attn": True,
        "attn2_has_gate": True,
    },
    "seed": 1,
    "add_tebd_to_repinit_out": False,
}


class MultiTaskTrainTest:
    """Share one read-only pretraining run across independent consumers."""

    descriptor: dict
    share_fitting: bool

    @classmethod
    def setUpClass(cls) -> None:
        workdir = tempfile.TemporaryDirectory(prefix="dp_mt_pretrain_")
        cls.addClassCleanup(workdir.cleanup)
        cls.checkpoint = os.path.join(workdir.name, "model.ckpt.pt")
        cls.curve = os.path.join(workdir.name, "lcurve.out")
        config = _make_multitask_config(
            cls.descriptor, share_fitting=cls.share_fitting, numb_steps=2
        )
        previous = os.getcwd()
        os.chdir(workdir.name)
        try:
            cls.config, links, _ = resolve_training(config)
            trainer = get_trainer(deepcopy(cls.config), shared_links=links)
            trainer.run()
            cls.models = trainer.wrapper.model
            cls.addClassCleanup(delattr, cls, "models")
        finally:
            os.chdir(previous)

    def setUp(self) -> None:
        workdir = tempfile.TemporaryDirectory(prefix="dp_mt_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)

    def test_multitask_train_and_restart(self) -> None:
        """The saved heads share the requested weights and keep their own codes."""
        with open(self.curve) as f:
            columns = next(f).lstrip("#").split()
            rows = [line.split() for line in f if not line.startswith("#")]
        assert rows and all(len(row) == len(columns) for row in rows)
        for task in ("model_1", "model_2"):
            assert any(task in column for column in columns)

        config = deepcopy(self.config)
        config["training"].update(numb_steps=3, save_freq=3)
        resumed = get_trainer(config, restart_model=self.checkpoint)
        assert resumed.start_step == 2
        first, second = (resumed.tasks[key].model for key in ("model_1", "model_2"))
        for key, task in resumed.tasks.items():
            torch.testing.assert_close(
                task.model.state_dict(), self.models[key].state_dict(), rtol=0, atol=0
            )
        for name, weight in first.get_descriptor().named_parameters():
            assert second.get_descriptor().get_parameter(name) is weight
        for name, weight in first.get_fitting_net().nets.named_parameters():
            other = second.get_fitting_net().nets.get_parameter(name)
            assert (other is weight) == self.share_fitting
        if self.share_fitting:
            for index, model in enumerate((first, second)):
                code = model.get_fitting_net().case_embd
                expected = torch.eye(2, dtype=code.dtype, device=code.device)[index]
                torch.testing.assert_close(code, expected)
        resumed.run()
        assert Path("model.ckpt-3.pt").is_file()

    def _check_extended_rows(
        self, name: str, value: torch.Tensor, previous: torch.Tensor
    ) -> None:
        """Boron follows the two original elements in the DPA3 vocabulary."""
        if name.endswith("emask.type_mask"):
            assert torch.all(value == 1)
            return
        axis = 1 if name.endswith(("out_bias", "out_std")) else 0
        assert value.shape[axis] == 3
        if name.endswith(("repflows.mean", "repflows.stddev")):
            scale = self.descriptor["repflow"]["fix_stat_std"]
            default = 0.0 if name.endswith("mean") else scale
            torch.testing.assert_close(value[2], torch.full_like(value[2], default))
        torch.testing.assert_close(value.narrow(axis, 0, 2), previous, msg=name)

    def test_multitask_finetune(self) -> None:
        """Resume, refit, rename and initialize heads from the same checkpoint."""
        config = _make_multitask_config(
            self.descriptor, share_fitting=self.share_fitting
        )
        if self.descriptor["type"] == "dpa3":
            config["model"]["shared_dict"]["my_type_map"] = ["O", "H", "B"]
        training = config["training"]
        branches = config["model"]["model_dict"]
        for task in ("model_3", "model_4"):
            for group in (
                branches,
                config["loss_dict"],
                training["model_prob"],
                training["data_dict"],
            ):
                group[task] = deepcopy(group["model_2"])
            training["data_dict"][task]["stat_file"] = f"./stat_files/{task}"
        for task in ("model_2", "model_3"):
            branches[task]["finetune_head"] = "model_2"
        source = TrainingSource.load(finetune_model=self.checkpoint)
        config, shared, rules = resolve_training(
            config, source, use_pretrain_script=True
        )
        trainer = get_trainer(
            config, source=source, shared_links=shared, finetune_links=rules
        )

        # Only the resumed head inherits its output calibration. The random
        # readout uses the first pretrained descriptor without fitting weights.
        for key, task in trainer.tasks.items():
            predecessor = "model_1" if key in ("model_1", "model_4") else "model_2"
            previous = self.models[predecessor].state_dict()
            actual = task.model.state_dict()
            assert previous.keys() == actual.keys()
            for name, value in actual.items():
                if key != "model_1" and name.endswith(("out_bias", "out_std")):
                    continue
                if key == "model_4" and ".fitting_net." in name:
                    continue
                expected = previous[name]
                if value.shape == expected.shape:
                    torch.testing.assert_close(value, expected, msg=f"{key}.{name}")
                else:
                    self._check_extended_rows(name, value, expected)

        if self.share_fitting:
            codes = [
                trainer.tasks[f"model_{index}"].model.get_fitting_net().case_embd
                for index in range(1, 5)
            ]
            expected = codes[0].new_tensor([[1, 0], [0, 1], [0, 1], [0, 0]])
            torch.testing.assert_close(torch.stack(codes), expected)
        trainer.run()
        assert Path("model.ckpt-1.pt").is_file()


class TestMultiTaskSeA(MultiTaskTrainTest, unittest.TestCase):
    """Independent fitting networks with a shared SE-A descriptor."""

    descriptor = _descriptor_se_e2_a
    share_fitting = False

    def test_restart_parameter_identity(self) -> None:
        """Equal-sized optimizer slots cannot move to another layer or task."""
        config = _make_multitask_config(self.descriptor)
        branches = config["model"]["model_dict"]
        training = config["training"]
        for group in (branches, config["loss_dict"], training["data_dict"]):
            group["model_3"] = deepcopy(group["model_1"])
        training["data_dict"]["model_3"].pop("stat_file")
        training["model_prob"] = dict.fromkeys(branches, 1 / 3)
        branches["model_2"]["descriptor"] = deepcopy(self.descriptor)
        branches["model_1"]["fitting_net"].update(
            neuron=[16, 16, 16], trainable=[False, True, False, True]
        )
        script = deepcopy(config)
        config["model"], links = preprocess_shared_params(config["model"])
        config = normalize(update_deepmd_input(config, warning=False), multi_task=True)
        get_trainer(deepcopy(config), shared_links=links).run()

        state = torch.load("model.ckpt.pt", map_location="cpu", weights_only=True)
        state.pop("optimizer_parameters")
        state["model"]["_extra_state"].pop("shared_links")
        torch.save(state, "legacy.pt")

        # Expanded checkpoints without link metadata rely on the original
        # component references to reconstruct the shared parameter identities.
        source = TrainingSource.load(init_model="legacy.pt", use_pretrain_script=True)
        prepared, shared_links, _ = resolve_training(script, source)
        initialized = get_trainer(prepared, source=source, shared_links=shared_links)
        owner = initialized.tasks["model_1"].model.get_descriptor()
        other = initialized.tasks["model_3"].model.get_descriptor()
        self.assertIs(next(owner.parameters()), next(other.parameters()))
        initialized._close_data_systems()

        # The frozen layer moves between two square matrices of equal width.
        frozen = deepcopy(config)
        fitting = frozen["model"]["model_dict"]["model_1"]["fitting_net"]
        fitting["trainable"] = [False, False, True, True]
        # Binding model_3 to model_2 leaves even the unique parameter names intact.
        rebound = deepcopy(links)
        rebound["my_descriptor"]["links"][0]["model_key"] = "model_2"
        for path in ("model.ckpt.pt", "legacy.pt"):
            resumed = get_trainer(
                deepcopy(config), restart_model=path, shared_links=links
            )
            self.assertEqual(resumed.start_step, 1)
            resumed._close_data_systems()
            for model, sharing in ((frozen, links), (config, rebound)):
                with self.assertRaisesRegex(ValueError, "optimizer parameter"):
                    get_trainer(
                        deepcopy(model), restart_model=path, shared_links=sharing
                    )

    def test_multitask_finetune_model_params(self) -> None:
        """Pretrained settings may replace the cutoff but preserve trainability."""
        from deepmd.train.prepare.finetune import (
            get_finetune_rules,
        )

        config = _make_multitask_config(self.descriptor)
        config["model"]["model_dict"]["model_2"]["finetune_head"] = "model_2"
        config["model"]["shared_dict"]["my_descriptor"].update(
            rcut_smth=0.75, trainable=False
        )
        model, _ = preprocess_shared_params(config["model"])
        source = TrainingSource.load(finetune_model=self.checkpoint)
        for inherit in (False, True):
            with self.subTest(change_model_params=inherit):
                resolved, links = get_finetune_rules(
                    source, deepcopy(model), change_model_params=inherit
                )
                for task, branch in resolved["model_dict"].items():
                    descriptor = branch["descriptor"]
                    self.assertEqual(
                        descriptor["rcut_smth"],
                        self.descriptor["rcut_smth"] if inherit else 0.75,
                    )
                    self.assertFalse(descriptor["trainable"])
                    self.assertEqual(links[task].type_map, ["O", "H"])
                self.assertTrue(links["model_1"].resuming)
                self.assertFalse(links["model_2"].resuming)

    def test_multitask_finetune_from_single_task(self) -> None:
        """Transfer one head with either shared or independent fitting weights."""
        # The same two frames have different condition means in the two tasks.
        finetune_config = _make_multitask_config(self.descriptor, share_fitting=True)
        fitting = finetune_config["model"]["shared_dict"]["my_fitting"]
        fitting.update(numb_fparam=1, numb_aparam=1)
        tasks = finetune_config["training"]["data_dict"]
        water = Path(WATER_DATA)
        natoms = np.loadtxt(water / "type.raw").size
        for offset, (key, task) in enumerate(tasks.items()):
            data = Path(key) / "set.000"
            data.mkdir(parents=True)
            for name in ("type.raw", "type_map.raw"):
                shutil.copyfile(water / name, data.parent / name)
            for name in ("box.npy", "coord.npy", "energy.npy", "force.npy"):
                np.save(data / name, np.load(water / "set.000" / name)[:2])
            condition = np.array([[1.0], [5.0]]) - 2.0 * offset
            np.save(data / "fparam.npy", condition)
            np.save(
                data / "aparam.npy", np.repeat(2.0 * condition + 1.0, natoms, axis=1)
            )
            for split in ("training_data", "validation_data"):
                task[split].update(systems=[key], batch_size=2)

        single_config = {
            "model": {
                "type_map": ["O", "H"],
                "descriptor": deepcopy(self.descriptor),
                "fitting_net": deepcopy(fitting),
                "data_stat_nbatch": 1,
            },
            "learning_rate": deepcopy(finetune_config["learning_rate"]),
            "loss": deepcopy(finetune_config["loss_dict"]["model_1"]),
            "training": {
                "training_data": deepcopy(tasks["model_1"]["training_data"]),
                "validation_data": deepcopy(tasks["model_1"]["validation_data"]),
                "numb_steps": 2,
                "seed": 10,
                "disp_file": "lcurve.out",
                "disp_freq": 1,
                "save_freq": 2,
            },
        }
        single_config, _, _ = resolve_training(single_config)
        trainer_st = get_trainer(single_config)
        trainer_st.run()
        ref_model = trainer_st.tasks["Default"].model
        finetune_config["model"]["model_dict"]["model_1"]["finetune_head"] = "Default"
        source = TrainingSource.load(finetune_model="model.ckpt.pt")
        finetune_config, shared_links_ft, finetune_links = resolve_training(
            finetune_config, source, use_pretrain_script=True
        )

        # The single-task source owns the zero code. A new task sharing its
        # fitting network must use a different code.
        shared_config = deepcopy(finetune_config)
        shared_config["training"]["save_ckpt"] = "shared.ckpt"
        shared = get_trainer(
            deepcopy(shared_config),
            source=source,
            shared_links=shared_links_ft,
            finetune_links=finetune_links,
        )
        inherited = shared.tasks["model_1"].model.get_fitting_net()
        fresh = shared.tasks["model_2"].model.get_fitting_net()
        for name, parameter in inherited.nets.named_parameters():
            self.assertIs(fresh.nets.get_parameter(name), parameter)
        self.assertEqual(inherited.case_embd.tolist(), [0, 0])
        self.assertEqual(fresh.case_embd.tolist(), [1, 0])
        for name in ("fparam_avg", "fparam_inv_std", "aparam_avg", "aparam_inv_std"):
            self.assertIs(getattr(inherited, name), getattr(fresh, name))
            torch.testing.assert_close(
                getattr(inherited, name), getattr(ref_model.get_fitting_net(), name)
            )

        shared.run()
        restarted = get_trainer(shared_config, restart_model="shared.ckpt-1.pt")
        self.addCleanup(restarted._close_data_systems)
        for key, task in shared.tasks.items():
            torch.testing.assert_close(
                restarted.tasks[key].model.state_dict(),
                task.model.state_dict(),
                rtol=0,
                atol=0,
            )

        # Independent readouts estimate their own input statistics.
        trainer_ft = get_trainer(
            deepcopy(finetune_config),
            source=source,
            shared_links={"my_descriptor": shared_links_ft["my_descriptor"]},
            finetune_links=finetune_links,
        )
        independent = trainer_ft.tasks["model_2"].model.get_fitting_net()
        self.assertEqual(independent.fparam_avg.tolist(), [1.0])
        self.assertEqual(independent.aparam_avg.tolist(), [3.0])
        transferred = trainer_ft.tasks["model_1"].model
        fresh_model = trainer_ft.tasks["model_2"].model
        actual = transferred.state_dict()
        for key, expected in ref_model.state_dict().items():
            if not key.endswith(("out_bias", "out_std")):
                torch.testing.assert_close(actual[key], expected, msg=key)
        torch.testing.assert_close(
            fresh_model.get_descriptor().state_dict(),
            ref_model.get_descriptor().state_dict(),
        )
        original = ref_model.get_fitting_net().nets
        assert any(
            not torch.equal(value, original.get_parameter(name))
            for name, value in independent.nets.named_parameters()
        )
        trainer_ft.run()
        self.assertTrue(Path("model.ckpt-1.pt").is_file())


class TestMultiTaskDPA3ShareFit(MultiTaskTrainTest, unittest.TestCase):
    """A mixed-type descriptor and a shared fitting network with case embeddings."""

    descriptor = deepcopy(_descriptor_dpa3)
    descriptor["repflow"]["fix_stat_std"] = 0.42
    share_fitting = True

    def test_freeze_head(self) -> None:
        """Export a trained head and reject missing or invalid head selections."""
        from deepmd.execution.bindings.models import (
            BaseModel,
        )
        from deepmd.export.checkpoint import (
            export_checkpoint,
        )
        from deepmd.export.serialization import (
            serialize_from_file,
        )

        checkpoint = self.checkpoint
        output = "frozen_model_1.pte"
        export_checkpoint(model=checkpoint, output=output, head="model_1")
        self.assertTrue(os.path.exists(output), "Frozen model not created")
        data = serialize_from_file(output)
        self.assertEqual(data["model_def_script"]["task"], "model_1")
        self.assertIn("model", data)
        self.assertIsInstance(BaseModel.deserialize(data["model"]), torch.nn.Module)
        with self.assertRaises(ValueError, msg="Should require --head"):
            export_checkpoint(model=checkpoint, output="frozen.pte", head=None)
        with self.assertRaises(ValueError, msg="Should reject invalid head"):
            export_checkpoint(model=checkpoint, output="frozen.pte", head="nonexistent")


@pytest.mark.parametrize(
    "descriptor",
    [_descriptor_dpa1, _descriptor_dpa2, _descriptor_dpa3],
    ids=["dpa1", "dpa2", "dpa3"],
)
def test_change_type_map_stat(descriptor: dict) -> None:
    """Preserve O/H statistics and initialize the new type with or without data."""
    config = _make_multitask_config(descriptor)
    config["model"], _ = preprocess_shared_params(config["model"])
    config = normalize(update_deepmd_input(config, warning=False), multi_task=True)
    model_config = config["model"]["model_dict"]["model_1"]

    def model_with_stats(type_map: list[str]) -> torch.nn.Module:
        params = deepcopy(model_config)
        params["type_map"] = type_map
        model = get_model(params).to(DEVICE)
        data = DeepmdDataSystem(
            systems=process_systems([WATER_DATA]),
            batch_size=1,
            test_size=1,
            type_map=type_map,
        )
        data.add_data_requirements(_energy_data_requirement)
        model.compute_or_load_stat(
            sampled_func=lambda: make_stat_input(data, 1), stat_file_path=None
        )
        return model

    old_types = ["O", "H"]
    new_types = [*old_types, "B"]
    source = model_with_stats(old_types)
    extended = model_with_stats(new_types)
    suffixes = ("mean", "stddev", "davg", "dstd", "out_bias", "out_std")
    for reference in (None, extended):
        model = deepcopy(source)
        model.change_type_map(new_types, model_with_new_type_stat=reference)
        after = model.state_dict()
        checked = 0
        for key, old in source.state_dict().items():
            if not key.endswith(suffixes) or old.shape == after[key].shape:
                continue
            new = after[key]
            (axis,) = [
                i
                for i, size in enumerate(old.shape)
                if size == len(old_types) and new.shape[i] == len(new_types)
            ]
            torch.testing.assert_close(
                new.narrow(axis, 0, len(old_types)), old, msg=key
            )
            added = new.select(axis, len(old_types))
            if reference is None:
                is_std = key.endswith(("stddev", "dstd", "out_std"))
                expected = torch.ones_like(added) if is_std else torch.zeros_like(added)
                torch.testing.assert_close(added, expected, msg=key)
            elif key.endswith(("stddev", "dstd")):
                # The water data have no B atoms. The reference still supplies
                # a descriptor scale for an unobserved type.
                expected = reference.state_dict()[key].select(axis, len(old_types))
                assert not torch.allclose(added, torch.ones_like(added)), key
                torch.testing.assert_close(added, expected, msg=key)
            checked += 1
        assert checked > 0


def test_steps_and_prob_follow_epoch_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one frame per batch, both tasks have the same epoch length."""
    monkeypatch.chdir(tmp_path)
    nframes = len(np.load(Path(WATER_DATA) / "set.000" / "coord.npy"))
    script = _make_multitask_config(_descriptor_se_e2_a)
    del script["training"]["numb_steps"]
    del script["training"]["model_prob"]
    script["training"]["num_epoch_dict"] = {"model_1": 1.0, "model_2": 3.0}
    config, links, _ = resolve_training(script)
    trainer = get_trainer(config, shared_links=links)
    assert trainer.num_steps == 4 * nframes
    np.testing.assert_allclose(
        [task.probability for task in trainer.tasks.values()], [0.25, 0.75]
    )


@REQUIRES_SUPPORTED_COMPILE
@pytest.mark.parametrize("shared", ["descriptor", "fitting", "both"])
def test_compile_multitask_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: str
) -> None:
    """A common trace is valid only for heads sharing both learned components."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(
        _descriptor_se_e2_a,
        share_fitting=shared != "descriptor",
        numb_steps=6 if shared == "both" else 2,
    )
    if shared == "fitting":
        # The same readout must respect different task-local neighbor limits.
        config["model"]["model_dict"]["model_2"]["descriptor"] = {
            **_descriptor_se_e2_a,
            "sel": [4, 8],
            "rcut_smth": 0.30,
            "rcut": 2.50,
            "seed": 2,
        }
    for loss in config["loss_dict"].values():
        loss.update(
            start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
        )

    tasks = config["training"]["data_dict"]
    if shared == "both":
        # The first batch size coincides with dim_case_embd. The shared
        # trace must broadcast each task's own code at both batch sizes.
        for index, (key, task) in enumerate(tasks.items(), start=1):
            systems = [f"{key}_6", f"{key}_4"]
            for offset, natoms in enumerate((6, 4), start=1):
                _generate_random_data_dir(
                    systems[offset - 1],
                    atom_types=[i % 2 for i in range(natoms)],
                    nframes=4,
                    seed=10 * index + offset,
                )
            task["training_data"].update(systems=systems, batch_size=[2, 3])
            task["validation_data"]["systems"] = systems[:1]
        sequence = [(0, 2, 6), (1, 3, 4), (0, 2, 6)]
    else:
        sequence = [(0, 1, np.loadtxt(Path(WATER_DATA) / "type.raw").size)]

    config, links, _ = resolve_training(config)
    eager = get_trainer(deepcopy(config), shared_links=deepcopy(links))
    config["training"]["enable_compile"] = True
    compiled = get_trainer(config, shared_links=links)
    compiled.wrapper.load_state_dict(eager.wrapper.state_dict())
    first, second = (task.executor for task in compiled.tasks.values())
    shared_cache = first._graphs is second._graphs
    assert shared_cache == (shared == "both")
    if shared != "descriptor":
        for task in compiled.tasks.values():
            assert task.model.get_fitting_net().case_embd.shape == (2,)

    for system, nframes, natoms in sequence:
        for key in tasks:
            with patch.object(dp_random, "choice", return_value=system):
                inputs, labels = eager.get_data(is_train=True, task_key=key)
            assert inputs["atype"].shape == (nframes, natoms)
            assert not labels["find_virial"] and not labels["find_atom_ener"]
            assert_compiled_training_matches_eager(
                compiled, eager, inputs, labels, task_key=key
            )
            assert len(compiled.tasks[key].executor._graphs) == 1
            eager._optimizer_step()
            compiled._optimizer_step()


def _gradients_at_fixed_weights(
    trainer: Trainer,
) -> list[dict[str, dict[str, torch.Tensor]]]:
    """Record each backward pass without advancing weights or the LR schedule."""
    modules = {key: task.model.get_fitting_net() for key, task in trainer.tasks.items()}
    modules["descriptor"] = next(iter(trainer.tasks.values())).model.get_descriptor()
    steps = []

    def record() -> bool:
        steps.append(
            {
                key: {
                    name: param.grad.detach().clone()
                    for name, param in module.named_parameters()
                    if param.grad is not None
                }
                for key, module in modules.items()
            }
        )
        return False

    with patch.object(trainer, "_optimizer_step", side_effect=record):
        trainer.run()
    return steps


@pytest.mark.usefixtures("deterministic_reductions")
def test_task_gradients(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match active head and descriptor gradients to each task trained in isolation."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(_descriptor_dpa3, numb_steps=2)
    config["model"]["shared_dict"]["my_type_map"] = ["O", "H", "C"]
    config["learning_rate"]["stop_lr"] = config["learning_rate"]["start_lr"]
    tasks = config["training"]["data_dict"]
    systems = [([0, 0, 1, 1, 1, 2], 42), ([0, 1, 1, 2, 2, 2, 2], 137)]
    for index, (key, (types, seed)) in enumerate(zip(tasks, systems, strict=True)):
        path = str(tmp_path / key)
        _generate_random_data_dir(
            path, atom_types=types, nframes=1, seed=seed, nfparam=2, naparam=3
        )
        for split in ("training_data", "validation_data"):
            tasks[key][split]["systems"] = [path]
        fitting = config["model"]["model_dict"][key]["fitting_net"]
        fitting.update(seed=index + 1, numb_fparam=2, numb_aparam=3)

    config["model"], links = preprocess_shared_params(config["model"])
    multi = get_trainer(
        normalize(
            update_deepmd_input(deepcopy(config), warning=False), multi_task=True
        ),
        shared_links=links,
    )
    first, second = (task.model.get_descriptor() for task in multi.tasks.values())
    for p, q in zip(first.parameters(), second.parameters(), strict=True):
        assert p.data_ptr() == q.data_ptr()
    with patch.object(
        multi, "select_task", side_effect=[multi.tasks[key] for key in tasks]
    ):
        actual = _gradients_at_fixed_weights(multi)

    for key, step in zip(tasks, actual, strict=True):
        # Copy the branch's statistics as well as its parameters so the
        # single-task loss sees exactly the same normalization.
        workdir = tmp_path / f"single_{key}"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        single_config = {
            "model": deepcopy(config["model"]["model_dict"][key]),
            "learning_rate": deepcopy(config["learning_rate"]),
            "loss": deepcopy(config["loss_dict"][key]),
            "training": {
                "training_data": deepcopy(tasks[key]["training_data"]),
                "validation_data": deepcopy(tasks[key]["validation_data"]),
                "numb_steps": 1,
                "seed": 10,
            },
        }
        single = get_trainer(
            normalize(update_deepmd_input(single_config, warning=False))
        )
        single.tasks["Default"].model.load_state_dict(
            multi.tasks[key].model.state_dict()
        )
        (reference,) = _gradients_at_fixed_weights(single)
        assert any(g.any() for g in reference["descriptor"].values())
        assert any(g.any() for g in reference["Default"].values())
        assert all(not step[other] for other in tasks if other != key)
        torch.testing.assert_close(
            step["descriptor"], reference["descriptor"], atol=1e-10, rtol=1e-10
        )
        torch.testing.assert_close(
            step[key], reference["Default"], atol=1e-10, rtol=1e-10
        )


def _shared_potential_config() -> dict:
    config = _make_multitask_config(
        {"type": "dpa4c", "channels": 8, "precision": "float64", "seed": 17},
        numb_steps=2,
        share_fitting=True,
    )
    shared = config["model"]["shared_dict"]
    shared["my_fitting"].pop("dim_case_embd")
    shared["interaction"] = {
        "type": "latent_charge",
        "charge_net": {"neuron": [8, 8], "seed": 23},
        "charge_constraint": {"source": "neutral"},
    }
    config["model"]["long_range"] = "interaction"
    return config


@pytest.mark.usefixtures("deterministic_reductions")
def test_shared_periodic_potential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Match a joint force loss to isolated tasks with distinct grids and exclusions."""
    monkeypatch.chdir(tmp_path)
    config = _shared_potential_config()
    config["model"]["shared_dict"]["interaction"].update(
        periodic=True, k_grid_mode="fixed"
    )
    config, links, _ = resolve_training(config)
    branches = config["model"]["model_dict"]
    single = {k: get_model(branch).to(DEVICE) for k, branch in branches.items()}
    coord = torch.tensor(
        [[[0.1, 0.1, 0.1], [1.2, 0.2, 0.3], [0.3, 1.1, 0.2]]],
        dtype=torch.float64,
        device=DEVICE,
    )
    atype = torch.tensor([[0, 1, 1]], device=DEVICE)
    cells = {
        key: torch.eye(3, device=DEVICE, dtype=coord.dtype).reshape(1, 9) * length
        for key, length in (("model_1", 6.5), ("model_2", 9.5))
    }
    for key, model in single.items():
        model.atomic_model.long_range.compute_input_stats([{"box": cells[key]}])
    bounds = [m.atomic_model.long_range.k_grid_bounds for m in single.values()]
    assert not torch.equal(*bounds)
    second = single["model_2"].get_descriptor()
    second.set_stat_mean_and_stddev(second.mean + 0.1, second.stddev * 1.5)
    torch.save(ModelState(single, config["model"]).state_dict(), "weights.pt")

    # Only the target descriptor excludes O-H. The reciprocal sum is global.
    branches["model_2"]["descriptor"]["exclude_types"] = [[0, 1]]
    trainer = get_trainer(config, init_model="weights.pt", shared_links=links)
    second.reinit_exclude([(0, 1)])
    losses = []
    for key, weight in (("model_1", 0.4), ("model_2", 0.6)):
        model = trainer.tasks[key].model
        expected = single[key](coord, atype, box=cells[key])
        actual = model(coord, atype, box=cells[key])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            model.atomic_model.long_range.k_grid_bounds,
            single[key].atomic_model.long_range.k_grid_bounds,
        )
        (weight * expected["force"].square().mean()).backward()
        charge = single[key].atomic_model.long_range.charge_net
        assert any(p.grad is not None and p.grad.any() for p in charge.parameters())
        losses.append(weight * actual["force"].square().mean())
    sum(losses).backward()
    first = trainer.tasks["model_1"].model
    other = trainer.tasks["model_2"].model
    slots = [p for group in trainer.optimizer.param_groups for p in group["params"]]
    assert set(slots) == set(first.parameters())
    assert len(slots) == len(set(slots))
    for name, parameter in first.named_parameters():
        assert parameter is other.get_parameter(name)
        a, b = (m.get_parameter(name).grad for m in single.values())
        if a is None:
            assert b is None and parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, a + b, atol=1e-10, rtol=1e-10)
    trainer.optimizer.step()
    alpha = first.atomic_model.long_range.kernel.log_alpha
    assert trainer.optimizer.state[alpha]["step"] == 1


@pytest.mark.usefixtures("deterministic_reductions")
def test_shared_potential_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume a curvature update on the potential trained by the energy task."""
    from ...cases.training.restart import (
        _assert_records_equal,
        _record_training,
        _write_lmdb,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / "data.lmdb"
    _write_lmdb(path, mixed=True, periodic=False)
    config = _shared_potential_config()
    config["loss_dict"]["model_2"].update(
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
        hvp={"num_probes": 2},
    )
    training = config["training"]
    training.update(seed=19, save_freq=1)
    for task in training["data_dict"].values():
        task.pop("validation_data")
        task["training_data"] = {"systems": str(path), "batch_size": "mix:7"}

    config["model"], links = preprocess_shared_params(config["model"])
    config = normalize(update_deepmd_input(config, warning=False), multi_task=True)
    trainer = get_trainer(deepcopy(config), shared_links=links)
    records = _record_training(trainer)
    assert [key for key, *_ in records] == ["model_1", "model_2"]
    resumed = get_trainer(config, restart_model="model.ckpt-1.pt")
    _assert_records_equal(records[1:], _record_training(resumed))
    for run in (trainer, resumed):
        energy, curvature = (task.model for task in run.tasks.values())
        assert set(energy.parameters()) == set(curvature.parameters())
        gradient = energy.atomic_model.long_range.kernel.log_alpha.grad
        assert gradient is not None and gradient.abs() > 0
    torch.testing.assert_close(
        trainer.tasks["model_1"].model.state_dict(),
        resumed.tasks["model_1"].model.state_dict(),
    )
    torch.testing.assert_close(
        trainer.optimizer.state_dict()["state"], resumed.optimizer.state_dict()["state"]
    )


if __name__ == "__main__":
    unittest.main()
