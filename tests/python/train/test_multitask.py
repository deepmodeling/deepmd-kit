# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task-specific and shared fitting heads, restart, transfer and gradient parity."""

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
from dataclasses import (
    replace,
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

from deepmd import (
    checkpoint,
    sampling_rng,
)
from deepmd.config.multi_task import (
    SharedGroup,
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
from deepmd.dpmodel import (
    build,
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
from deepmd.options import (
    read_json,
)
from deepmd.train.loop import (
    Trainer,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
    optimizer_parameters,
)
from deepmd.train.workflow import (
    resolve_training,
)

from ...cases.models.bounded_descriptors import (
    descriptor_dpa3,
)
from ...cases.paths import (
    WATER_TRAIN,
)
from ...cases.training.compiled import (
    compare_training_step,
    paired_trainers,
)
from ...cases.training.multitask import (
    _descriptor_se_e2_a,
    _generate_random_data_dir,
    _make_multitask_config,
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


_descriptor_dpa3 = deepcopy(descriptor_dpa3)
_descriptor_dpa3["repflow"]["fix_stat_std"] = 0.42


class MultiTaskTrainTest:
    """Share one read-only pretraining run across independent consumers."""

    descriptor: dict
    share_fitting: bool

    @classmethod
    def _training_input(cls, numb_steps: int) -> dict:
        config = _make_multitask_config(
            cls.descriptor, share_fitting=cls.share_fitting, numb_steps=numb_steps
        )
        if cls.share_fitting:
            # Two pretrained cases and one independent random readout.
            config["model"]["shared_dict"]["my_fitting"]["dim_case_embd"] = 3
        return config

    @classmethod
    def setUpClass(cls) -> None:
        workdir = tempfile.TemporaryDirectory(prefix="dp_mt_pretrain_")
        cls.addClassCleanup(workdir.cleanup)
        cls.checkpoint = os.path.join(workdir.name, "model.ckpt.pt")
        config = cls._training_input(2)
        previous = os.getcwd()
        os.chdir(workdir.name)
        try:
            cls.config, bindings = resolve_training(config)
            trainer = Trainer(deepcopy(cls.config), bindings)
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
        config = deepcopy(self.config)
        config["training"].update(numb_steps=3, save_freq=3)
        source = TrainingSource.load(restart_model=self.checkpoint)
        resumed = Trainer(*resolve_training(config, source))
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
                expected = torch.eye(3, dtype=code.dtype, device=code.device)[index]
                torch.testing.assert_close(code, expected)
        result = resumed.run()
        assert result.tasks == tuple(resumed.tasks)
        assert result.final_checkpoint.path == Path("model.ckpt-3.pt").resolve()
        assert result.final_checkpoint.path.is_file()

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
        config = self._training_input(1)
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
        trainer = Trainer(*resolve_training(config, source, use_pretrain_script=True))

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
            expected = codes[0].new_tensor([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]])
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
        Trainer(*resolve_training(deepcopy(config))).run()

        state = torch.load("model.ckpt.pt", map_location="cpu", weights_only=True)
        state.pop("optimizer_parameters")
        state["model"]["_extra_state"].pop("shared_links")
        torch.save(state, "without_parameter_names_and_links.pt")

        # Expanded checkpoints without link metadata rely on the original
        # component references to reconstruct the shared parameter identities.
        training["save_dir"] = "initialized"
        source = TrainingSource.load(init_model="without_parameter_names_and_links.pt")
        initialized = Trainer(
            *resolve_training(deepcopy(config), source, use_pretrain_script=True)
        )
        self.addCleanup(initialized.close)
        owner = initialized.tasks["model_1"].model.get_descriptor()
        other = initialized.tasks["model_3"].model.get_descriptor()
        self.assertIs(next(owner.parameters()), next(other.parameters()))

        # The frozen layer moves between two square matrices of equal width.
        frozen = deepcopy(config)
        fitting = frozen["model"]["model_dict"]["model_1"]["fitting_net"]
        fitting["trainable"] = [False, False, True, True]
        # Binding model_3 to model_2 leaves even the unique parameter names intact.
        rebound = deepcopy(config)
        groups = rebound["model"]["model_dict"]
        groups["model_1"]["descriptor"], groups["model_2"]["descriptor"] = (
            groups["model_2"]["descriptor"],
            groups["model_1"]["descriptor"],
        )
        with self.assertRaisesRegex(ValueError, "optimizer_parameters"):
            TrainingSource.load(restart_model="without_parameter_names_and_links.pt")
        source = TrainingSource.load(restart_model="model.ckpt.pt")
        resumed = Trainer(*resolve_training(deepcopy(config), source))
        self.assertEqual(resumed.start_step, 1)
        resumed.close()
        with self.assertRaisesRegex(ValueError, "optimizer parameter"):
            Trainer(*resolve_training(frozen, source))
        with self.assertRaisesRegex(ValueError, "shared_links and references"):
            Trainer(*resolve_training(rebound, source))

    def test_multitask_finetune_model_params(self) -> None:
        """Pretrained settings may replace the cutoff but preserve trainability."""
        from deepmd.train.prepare.inheritance import (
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
        water = Path(WATER_TRAIN)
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
        single_config, _ = resolve_training(single_config)
        trainer_st = Trainer(single_config)
        trainer_st.run()
        ref_model = trainer_st.tasks["Default"].model
        finetune_config["model"]["model_dict"]["model_1"]["finetune_head"] = "Default"
        source = TrainingSource.load(finetune_model="model.ckpt.pt")
        shared_config, bindings = resolve_training(
            deepcopy(finetune_config), source, use_pretrain_script=True
        )

        # The single-task source owns the zero code. A new task sharing its
        # fitting network must use a different code.
        shared_config["training"]["save_ckpt"] = "shared.ckpt"
        shared = Trainer(deepcopy(shared_config), bindings)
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
        restart = TrainingSource.load(restart_model="shared.ckpt-1.pt")
        restarted = Trainer(*resolve_training(shared_config, restart))
        self.addCleanup(restarted.close)
        for key, task in shared.tasks.items():
            torch.testing.assert_close(
                restarted.tasks[key].model.state_dict(),
                task.model.state_dict(),
                rtol=0,
                atol=0,
            )

        # Independent readouts estimate their own input statistics.
        finetune_config["training"]["save_ckpt"] = "independent.ckpt"
        for model in finetune_config["model"]["model_dict"].values():
            model["fitting_net"] = deepcopy(fitting)
        trainer_ft = Trainer(
            *resolve_training(finetune_config, source, use_pretrain_script=True)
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
        self.assertTrue(Path("independent.ckpt-1.pt").is_file())


class TestMultiTaskDPA3ShareFit(MultiTaskTrainTest, unittest.TestCase):
    """A mixed-type descriptor and a shared fitting network with case embeddings."""

    descriptor = _descriptor_dpa3
    share_fitting = True

    def test_freeze_head(self) -> None:
        """Freezing the second case preserves its code in the shared fitting net."""
        from deepmd import (
            deploy,
            execution,
            infer,
        )
        from deepmd.structures import (
            AtomicFrames,
        )

        output = Path("frozen.pt2")
        with self.assertRaisesRegex(ValueError, "model_1.*model_2"):
            deploy.freeze(self.checkpoint, output)
        with self.assertRaisesRegex(ValueError, "nonexistent.*model_1.*model_2"):
            deploy.freeze(self.checkpoint, output, task="nonexistent")
        self.assertFalse(output.exists())

        frames = AtomicFrames(
            np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]]),
            np.array([0, 1, 1]),
            type_map=tuple(self.models["model_2"].get_type_map()),
        )
        names = ("energy", "force", "virial")
        with (
            infer.open_session(self.models["model_1"], device="cpu") as first,
            infer.open_session(self.models["model_2"], device="cpu") as second,
        ):
            expected = second.predict(frames, outputs=names)
            other = first.predict(frames, outputs=("force",))
            assert not np.allclose(other["force"], expected["force"])

        artifact = deploy.freeze(
            self.checkpoint,
            output,
            task="model_2",
            entries=(
                (
                    execution.Request(outputs=names),
                    execution.Target(torch.device("cpu")),
                ),
            ),
        )
        with infer.open_session(artifact.path, device="cpu") as deployed:
            self.assertEqual(deployed.task, "model_2")
            actual = deployed.predict(frames, outputs=names)
        for name in names:
            np.testing.assert_allclose(
                actual[name], expected[name], rtol=1e-9, atol=1e-9, equal_nan=False
            )


@pytest.mark.parametrize(
    "descriptor",
    [_descriptor_dpa1, _descriptor_dpa2, _descriptor_dpa3],
    ids=["dpa1", "dpa2", "dpa3"],
)
def test_change_type_map_stat(descriptor: dict) -> None:
    """Preserve O/H statistics and initialize the new type with or without data."""
    config = _make_multitask_config(descriptor)
    config, _ = resolve_training(config)
    model_config = config["model"]["model_dict"]["model_1"]

    def model_with_stats(type_map: list[str]) -> torch.nn.Module:
        params = deepcopy(model_config)
        params["type_map"] = type_map
        model = build(params).to(DEVICE)
        data = DeepmdDataSystem(
            systems=process_systems([WATER_TRAIN]),
            batch_size=1,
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
    extended.atomic_model.out_bias[:, 2] = -2.5
    extended.atomic_model.out_std[:, 2] = 1.25
    suffixes = ("mean", "stddev", "out_bias", "out_std")
    for reference in (None, extended):
        model = deepcopy(source)
        model.change_type_map(new_types, model_with_new_type_stat=reference)
        after = model.state_dict()
        checked = set()
        for key, old in source.state_dict().items():
            if not key.endswith(suffixes):
                continue
            new = after[key]
            axis = int(key.endswith(("out_bias", "out_std")))
            assert old.size(axis) == len(old_types), key
            assert new.size(axis) == len(new_types), key
            torch.testing.assert_close(
                new.narrow(axis, 0, len(old_types)), old, msg=key
            )
            added = new.select(axis, len(old_types))
            if reference is None:
                # Fixed scales apply to every element, even without samples.
                scale = descriptor.get("repflow", {}).get("fix_stat_std", 1.0)
                if key.endswith("stddev"):
                    expected = torch.full_like(added, scale)
                elif key.endswith("out_std"):
                    expected = torch.ones_like(added)
                else:
                    expected = torch.zeros_like(added)
            else:
                expected = reference.state_dict()[key].select(axis, len(old_types))
                if key.endswith("stddev"):
                    assert not torch.allclose(expected, torch.ones_like(expected)), key
            torch.testing.assert_close(added, expected, msg=key)
            checked.add(key.rsplit(".", 1)[-1])
        assert checked == set(suffixes)


def test_steps_and_prob_follow_epoch_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one frame per batch, both tasks have the same epoch length."""
    monkeypatch.chdir(tmp_path)
    nframes = len(np.load(Path(WATER_TRAIN) / "set.000" / "coord.npy"))
    script = _make_multitask_config(_descriptor_se_e2_a)
    del script["training"]["numb_steps"]
    del script["training"]["model_prob"]
    script["training"]["num_epoch_dict"] = {"model_1": 1.0, "model_2": 3.0}
    trainer = Trainer(*resolve_training(script))
    assert trainer.num_steps == 4 * nframes
    np.testing.assert_allclose(
        [task.probability for task in trainer.tasks.values()], [0.25, 0.75]
    )
    trainer.close()


def test_disjoint_task_parameters() -> None:
    """Interleaved matrices can be independent even when their storage is common."""
    storage = torch.zeros(2, 4)
    first = torch.nn.Linear(2, 2, bias=False)
    second = torch.nn.Linear(2, 2, bias=False)
    first.weight = torch.nn.Parameter(storage[:, ::2])
    second.weight = torch.nn.Parameter(storage[:, 1::2])
    first.register_buffer("mean", torch.ones(2, dtype=torch.float64))
    second.register_buffer("mean", first.mean)
    models = TaskModels({"A": first, "B": second})
    assert len(list(models.parameters())) == 2
    models.float()
    assert first.mean is second.mean
    second.weight = torch.nn.Parameter(storage[:, 1:3])
    with pytest.raises(ValueError, match=r"A\.weight.*B\.weight.*overlap"):
        TaskModels({"A": first, "B": second})


def test_shared_fitting_checks_features_before_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The input width of a shared fitting is determined by each descriptor."""
    monkeypatch.chdir(tmp_path)
    script = _make_multitask_config(_descriptor_se_e2_a, share_fitting=True)
    branch = script["model"]["model_dict"]["model_2"]
    branch["descriptor"] = {**_descriptor_se_e2_a, "axis_neuron": 2}
    with pytest.raises(ValueError, match="matching dim_descrpt"):
        Trainer(*resolve_training(script))
    assert not Path("stat_files").exists()


def test_partial_sharing_checks_owner_before_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require compatible embedding widths and preserve recorded link order."""
    monkeypatch.chdir(tmp_path)
    _generate_random_data_dir("data", [0, 1, 1], nframes=2, seed=1)
    script = _make_multitask_config({**_descriptor_dpa1, "attn_layer": 0}, "data")
    branch = script["model"]["model_dict"]["model_2"]
    branch["descriptor"] = "my_descriptor:1"
    branch["spin"] = {"use_spin": [0], "virtual_scale": 0.2}
    with pytest.raises(ValueError, match=r"embedding_net.*matching shape"):
        Trainer(*resolve_training(deepcopy(script)))
    assert not Path("stat_files").exists()

    # Retain the partial link first, as in the spin-first record, with two
    # compatible embeddings. Only the full link can own the group.
    del branch["spin"]
    original = deepcopy(script)
    config, bindings = resolve_training(script)
    assert script == original
    assert resolve_training(script)[1].shared_links == bindings.shared_links
    expected = tuple(reversed(bindings.shared_links["my_descriptor"].links))
    bindings = replace(
        bindings,
        shared_links={"my_descriptor": SharedGroup(expected)},
        output="out.json",
    )
    Trainer(deepcopy(config), bindings).run()
    resolved, links = resolve_training(read_json("out.json"))
    assert resolved["model"]["model_dict"] == config["model"]["model_dict"]
    assert links.shared_links["my_descriptor"].links == tuple(reversed(expected))
    saved = torch.load("model.ckpt.pt", map_location="cpu", weights_only=True)
    assert saved["model"]["_extra_state"]["shared_links"]["my_descriptor"] == {
        "type": "DescrptDPA1",
        "links": [
            {"model_key": "model_2", "shared_type": "descriptor", "shared_level": 1},
            {"model_key": "model_1", "shared_type": "descriptor", "shared_level": 0},
        ],
    }
    archive = checkpoint.read("model.ckpt.pt")
    models = archive.restore_tasks()
    checkpoint.write("weights.pt", models)
    source = TrainingSource.load(init_model="weights.pt")
    assert source.shared_links == models.shared_links == archive.shared_links
    # A v3 state records the component groups with a tensor at each use.
    expanded = deepcopy(archive.state)
    del expanded["_extra_state"]["model_version"]
    references = expanded["_extra_state"].pop("references")
    checkpoint.write("converted.pt", expanded)
    converted = checkpoint.read("converted.pt")
    assert converted.state["_extra_state"]["references"] == references

    # Direct bindings need no component group to identify optimizer slots.
    explicit = deepcopy(converted.state)
    explicit["_extra_state"]["shared_links"] = {}
    checkpoint.write("explicit.pt", explicit)
    for path in ("weights.pt", "explicit.pt"):
        original["training"]["save_dir"] = f"initialized-{path}"
        source = TrainingSource.load(init_model=path)
        with closing(
            Trainer(*resolve_training(original, source, use_pretrain_script=True))
        ) as trainer:
            assert optimizer_parameters(trainer.wrapper) == optimizer_parameters(models)

    models.change_type_map(["H", "O"])
    checkpoint.write("reordered.pt", models)
    reordered = checkpoint.read("reordered.pt").restore_tasks()
    left, right = (model.get_descriptor() for model in reordered.values())
    assert left.get_type_map() == right.get_type_map() == ["H", "O"]
    assert set(left.parameters()) & set(right.parameters()) == set(
        left.type_embedding.parameters()
    )

    # Equal values in independent tensors do not establish shared identity.
    raw = saved["model"]
    aliases = raw["_extra_state"]["references"]
    alias = next(iter(aliases))
    raw[alias] = raw[aliases.pop(alias)].clone()
    with pytest.raises(ValueError, match="shared_links and references"):
        checkpoint.write("split.pt", raw)

    torch.save(saved, "split-training.pt")
    for mode in ("init", "restart"):
        broken = TrainingSource.from_path("split-training.pt", mode=mode)
        with pytest.raises(ValueError, match="shared_links and references"):
            Trainer(*resolve_training(original, broken))

    source = TrainingSource.load(restart_model="model.ckpt.pt")
    resumed = Trainer(*resolve_training(config, source))
    try:
        assert source.shared_links["my_descriptor"].links == expected
        left, right = (task.model.get_descriptor() for task in resumed.tasks.values())
        aliases = set(left.parameters()).intersection(right.parameters())
        assert aliases and aliases == set(left.type_embedding.parameters())
    finally:
        resumed.close()


@pytest.mark.parametrize("shared", ["descriptor", "fitting", "embedding", "both"])
def test_compile_multitask_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: str
) -> None:
    """A common trace is valid only for heads sharing both learned components."""
    monkeypatch.chdir(tmp_path)
    descriptor = (
        {**_descriptor_dpa1, "attn_layer": 0}
        if shared == "embedding"
        else _descriptor_se_e2_a
    )
    config = _make_multitask_config(
        descriptor,
        share_fitting=shared != "descriptor",
        numb_steps=6 if shared in ("both", "embedding") else 2,
    )
    model = config["model"]
    if shared == "both":
        # Frozen weights are task inputs. The first task supplies the same
        # tensor twice, while the second needs two independent values.
        for seed in (1, 2, 3):
            model["shared_dict"][f"frozen_{seed}"] = {
                **descriptor,
                "trainable": False,
                "seed": seed,
            }
        for branch, pair in zip(
            model["model_dict"].values(), [(1, 1), (2, 3)], strict=True
        ):
            branch["descriptor"] = {
                "type": "hybrid",
                "list": ["my_descriptor", *(f"frozen_{i}" for i in pair)],
            }
    elif shared == "embedding":
        model["model_dict"]["model_2"]["descriptor"] = "my_descriptor:1"
    elif shared == "fitting":
        # The same readout must respect different task-local neighbor limits.
        model["model_dict"]["model_2"]["descriptor"] = {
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
    if shared in ("both", "embedding"):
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
        sequence = [(0, 1, np.loadtxt(Path(WATER_TRAIN) / "type.raw").size)]

    with paired_trainers(config) as (eager, compiled):
        first, second = (task.executor for task in compiled.tasks.values())
        shared_cache = first._graphs is second._graphs
        assert shared_cache == (shared == "both")
        if shared == "embedding":
            left, right = (
                task.model.get_descriptor() for task in compiled.tasks.values()
            )
            aliases = set(left.parameters()).intersection(right.parameters())
            assert aliases and aliases == set(left.type_embedding.parameters())
        if shared != "descriptor":
            for task in compiled.tasks.values():
                assert task.model.get_fitting_net().case_embd.shape == (2,)

        for system, nframes, natoms in sequence:
            for key in tasks:
                with patch.object(sampling_rng, "choice", return_value=system):
                    inputs, labels = eager.next_batch(is_train=True, task_key=key)
                assert inputs["atype"].shape == (nframes, natoms)
                assert not labels["find_virial"] and not labels["find_atom_ener"]
                compare_training_step(compiled, eager, inputs, labels, task_key=key)


def _gradients_at_fixed_weights(
    trainer: Trainer,
) -> list[dict[str, dict[str, torch.Tensor]]]:
    """Record each backward pass without advancing weights or the LR schedule."""
    modules = {key: task.model.get_fitting_net() for key, task in trainer.tasks.items()}
    modules["descriptor"] = next(iter(trainer.tasks.values())).model.get_descriptor()
    steps = []

    def record(*, scaled: bool) -> bool:
        assert not scaled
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
    config = _make_multitask_config(descriptor_dpa3, numb_steps=2)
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

    branches, _ = preprocess_shared_params(config["model"])
    multi = Trainer(*resolve_training(config))
    first, second = (task.model.get_descriptor() for task in multi.tasks.values())
    for name, parameter in first.named_parameters():
        assert second.get_parameter(name) is parameter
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
            "model": branches["model_dict"][key],
            "learning_rate": config["learning_rate"],
            "loss": config["loss_dict"][key],
            "training": {
                "training_data": tasks[key]["training_data"],
                "validation_data": tasks[key]["validation_data"],
                "numb_steps": 1,
                "seed": 10,
            },
        }
        single = Trainer(*resolve_training(single_config))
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


def test_shared_statistics_use_the_pooled_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measure each branch's realized scale with its own excluded pairs."""
    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )

    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(
        {
            "type": "dpa4c",
            "channels": 8,
            "rcut": 4.0,
            "density_floor": 2.0,
            "precision": "float64",
            "seed": 11,
        }
    )
    probabilities = {"model_1": 0.25, "model_2": 0.75}
    config["training"]["model_prob"] = probabilities
    for i, (key, data) in enumerate(config["training"]["data_dict"].items()):
        path = str(tmp_path / key)
        _generate_random_data_dir(
            path, atom_types=[0, 1] * (4 + i), nframes=1, seed=12 + i
        )
        for split in ("training_data", "validation_data"):
            data[split].update(systems=[path], batch_size=1)
    config, bindings = resolve_training(config)
    config["model"]["model_dict"]["model_2"]["descriptor"]["exclude_types"] = [[0, 1]]
    with closing(Trainer(config, bindings)) as trainer:
        first, second = (task.model.get_descriptor() for task in trainer.tasks.values())
        assert first.envelope_mass is second.envelope_mass
        assert not torch.equal(first.stddev, second.stddev)

        # Each task caches its own atom count and mean before parameter sharing.
        masses, weights = [], []
        for key, probability in probabilities.items():
            directory = Path(config["training"]["data_dict"][key]["stat_file"])
            (record,) = directory.rglob("dpa4_envelope_mass_*")
            count, mass = np.load(record)
            masses.append(mass)
            weights.append(probability * count)
        assert not np.isclose(*masses)
        assert first.envelope_mass.item() == pytest.approx(
            np.average(masses, weights=weights), rel=1e-12
        )

        for task in trainer.tasks.values():
            descriptor = task.model.get_descriptor()
            (sample,) = task.sample()
            # Calibration constructs the graph in the descriptor's FP64
            # geometry precision, even when the reader supplies FP32 samples.
            coord = torch.as_tensor(
                sample["coord"], dtype=torch.float64, device=DEVICE
            ).reshape(1, -1, 3)
            types = torch.as_tensor(sample["atype"], device=DEVICE).reshape(1, -1)
            box = torch.as_tensor(
                sample["box"], dtype=torch.float64, device=DEVICE
            ).reshape(-1, 9)
            graph = build_neighbor_graph(coord, types, box, descriptor.get_rcut())
            values = descriptor.call_graph(graph, types.flatten()).invariant
            geometry = values[:, : -descriptor.channels]
            target = (
                descriptor.type_embedding()[: descriptor.ntypes].square().mean().sqrt()
            )
            rms = geometry.square().mean(0).sqrt()
            torch.testing.assert_close(
                rms, target.expand_as(rms), atol=1e-12, rtol=1e-12
            )
            assert geometry[:, -2:].mean(0).abs().max() < 1e-12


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
@pytest.mark.parametrize("component", ["charge_net", "kernel"])
def test_shared_interaction_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    """Only the referenced network shares parameters and input moments on restart."""
    from ...cases.training.restart import (
        _assert_records_equal,
        _record_training,
        _snapshot_update,
        _write_lmdb,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    config = _shared_potential_config()
    model = config["model"]
    shared = model["shared_dict"]
    interaction = shared.pop(model.pop("long_range"))
    fitting = shared.pop("my_fitting")
    shared["common"] = (
        interaction["charge_net"] if component == "charge_net" else {"type": "les"}
    )
    training = config["training"]
    training.update(seed=11, save_freq=1, model_prob={"model_1": 0.25, "model_2": 0.75})
    for i, (key, branch) in enumerate(model["model_dict"].items()):
        branch["fitting_net"] = {
            **fitting,
            "dim_case_embd": 2,
            "numb_fparam": 1,
            "default_fparam": [[2.0], [6.0]][i],
        }
        branch["long_range"] = {
            **interaction,
            "kernel": {"type": ("les", "sog")[i]},
            component: "common",
        }
        path = tmp_path / f"{key}.lmdb"
        _write_lmdb(path, mixed=True, periodic=False, seed=10 + i)
        task = training["data_dict"][key]
        task.pop("validation_data")
        task["training_data"] = {"systems": str(path), "batch_size": "mix:7"}

    resolved, bindings = resolve_training(config)
    trainer = Trainer(resolved, bindings)
    records = _record_training(trainer, snapshot=_snapshot_update)
    assert [key for key, *_ in records] == ["model_1", "model_2"]
    restart = TrainingSource.load(restart_model="model.ckpt-1.pt")
    assert restart.shared_links == bindings.shared_links
    resolved["training"]["save_dir"] = "replay"
    resumed = Trainer(*resolve_training(resolved, restart))
    a, b = (task.model.atomic_model for task in resumed.tasks.values())
    assert set(a.fitting_net.parameters()).isdisjoint(b.fitting_net.parameters())
    assert (
        a.fitting_net.case_embd.tolist() == b.fitting_net.case_embd.tolist() == [1, 0]
    )
    left, right = a.long_range, b.long_range
    common = set(getattr(left, component).parameters())
    assert common and common == set(left.parameters()).intersection(right.parameters())
    assert all(resumed.optimizer.state[p]["step"] == 1 for p in common)
    x, y = left.charge_net, right.charge_net
    assert x.default_fparam_tensor.item() == 2 and y.default_fparam_tensor.item() == 6
    if component == "charge_net":
        assert type(left.kernel) is not type(right.kernel)
        assert x.fparam_avg is y.fparam_avg and x.fparam_avg.item() == 5
        assert x.case_embd.tolist() == [1, 0] and y.case_embd.tolist() == [0, 1]
    else:
        assert x.fparam_avg.item() == 2 and y.fparam_avg.item() == 6
        assert x.case_embd.tolist() == y.case_embd.tolist() == [1, 0]
    _assert_records_equal(
        records[1:], _record_training(resumed, snapshot=_snapshot_update)
    )
    resumed.wrapper.float()
    assert (x.fparam_avg is y.fparam_avg) == (component == "charge_net")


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
    script = deepcopy(config)
    config, _ = resolve_training(config)
    branches = config["model"]["model_dict"]
    single = {k: build(branch).to(DEVICE) for k, branch in branches.items()}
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
    torch.save(TaskModels(single, config["model"]).state_dict(), "weights.pt")

    # Only the target descriptor excludes O-H. The reciprocal sum is global.
    source = TrainingSource.load(init_model="weights.pt")
    target, bindings = resolve_training(script, source)
    target["model"]["model_dict"]["model_2"]["descriptor"]["exclude_types"] = [[0, 1]]
    trainer = Trainer(target, bindings)
    second.reinit_exclude([(0, 1)])
    losses = []
    for key, weight in (("model_1", 0.4), ("model_2", 0.6)):
        model = trainer.tasks[key].model
        expected = forward_graph(single[key], coord, atype, box=cells[key])
        actual = forward_graph(model, coord, atype, box=cells[key])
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
    trainer.close()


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

    trainer = Trainer(*resolve_training(deepcopy(config)))
    records = _record_training(trainer)
    assert [key for key, *_ in records] == ["model_1", "model_2"]
    restart = TrainingSource.load(restart_model="model.ckpt-1.pt")
    training["save_dir"] = "replay"
    resumed = Trainer(*resolve_training(config, restart))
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


_FRAMES = {"default": 3, "single": 1, "water": 5}
_DEFAULT = [1.0, 0.0]
_PROTECTION = 5e-3


def _shared_config(probabilities: tuple[float, ...]) -> dict:
    return {
        "model": {
            "shared_dict": {
                "elements": ["O", "H"],
                "environment": _descriptor_se_e2_a.copy(),
                "head": {
                    "neuron": [16, 16],
                    "numb_fparam": 2,
                    "dim_case_embd": 3,
                    "default_fparam": _DEFAULT,
                    "seed": 1,
                },
            },
            "model_dict": {
                key: {
                    "type_map": "elements",
                    "descriptor": "environment",
                    "fitting_net": "head",
                    "data_stat_nbatch": 1,
                    "data_stat_protect": _PROTECTION,
                }
                for key in _FRAMES
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.5e-8,
        },
        "loss_dict": {key: {"type": "ener"} for key in _FRAMES},
        "training": {
            "model_prob": dict(zip(_FRAMES, probabilities, strict=True)),
            "data_dict": {
                key: {
                    "stat_file": f"stats/{key}",
                    "training_data": {"systems": [key], "batch_size": batch_size},
                }
                for key, batch_size in _FRAMES.items()
            },
            "numb_steps": 1,
            "seed": 10,
            "save_freq": 1,
        },
    }


@pytest.mark.parametrize("probabilities", [(0.1, 0.3, 0.6), (0.0, 0.3, 0.7)])
def test_task_statistics_and_case_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probabilities: tuple[float, ...]
) -> None:
    """Local caches retain unweighted samples, including missing inputs with defaults."""
    monkeypatch.chdir(tmp_path)
    for seed, (key, frames) in enumerate(_FRAMES.items()):
        _generate_random_data_dir(
            key, [0, 0, 1, 1, 1, 1], frames, seed, nfparam=0 if key == "default" else 2
        )
    trainer = Trainer(*resolve_training(_shared_config(probabilities)))

    arrays = []
    heads = []
    for key, frames in _FRAMES.items():
        rows = (
            np.tile(_DEFAULT, (frames, 1))
            if key == "default"
            else np.load(Path(key) / "set.000" / "fparam.npy")
        )
        arrays.append(rows)
        expected = np.stack(
            [
                np.full(rows.shape[1], len(rows)),
                rows.mean(axis=0),
                ((rows - rows.mean(axis=0)) ** 2).sum(axis=0),
            ],
            axis=1,
        )
        np.testing.assert_almost_equal(
            np.load(f"stats/{key}/O H/fparam_centered_moments"), expected
        )
        heads.append(trainer.tasks[key].model.atomic_model.fitting_net)

    base = heads[0]
    for head in heads[1:]:
        assert head.fparam_avg is base.fparam_avg
        assert head.fparam_inv_std is base.fparam_inv_std
    values = np.concatenate(arrays)
    weights = np.repeat(probabilities, [len(rows) for rows in arrays])
    avg = np.average(values, axis=0, weights=weights)
    std = np.sqrt(np.average((values - avg) ** 2, axis=0, weights=weights))
    np.testing.assert_almost_equal(base.fparam_avg.detach().cpu().numpy(), avg)
    np.testing.assert_almost_equal(
        base.fparam_inv_std.detach().cpu().numpy(), 1 / np.maximum(std, _PROTECTION)
    )
    codes = torch.stack([head.case_embd.reshape(-1) for head in heads])
    torch.testing.assert_close(
        codes, torch.eye(3, dtype=codes.dtype, device=codes.device)
    )
    trainer.close()


def _pooled_env_stat(
    stat_dirs: list[Path], probs: tuple[float, float], type_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute probability-weighted mean and stddev from cached raw environment moments."""
    from deepmd.dpmodel.stats import (
        DEFAULT_STAT_PROTECT,
    )

    def combine(prefix: str) -> tuple[float, float]:
        number, total, sq = sum(
            prob * np.load(next(d.rglob(f"{prefix}_{type_index}")))
            for d, prob in zip(stat_dirs, probs, strict=True)
        )
        avg = total / number
        std = max(np.sqrt(max(sq / number - avg * avg, 0.0)), DEFAULT_STAT_PROTECT)
        return float(avg), float(std)

    r_avg, r_std = combine("r")
    _, a_std = combine("a")
    return np.array([r_avg, 0.0, 0.0, 0.0]), np.array([r_std, a_std, a_std, a_std])


def test_finetune_partial_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial reference supplies only the retained rows of its embedding."""
    monkeypatch.chdir(tmp_path)
    descriptor = {**_descriptor_dpa1, "attn_layer": 0, "precision": "float64"}
    script = resolve_training(_make_multitask_config(descriptor))[0]["model"]
    script["model_dict"]["model_2"]["descriptor"]["seed"] = 2
    models = {key: build(deepcopy(task)) for key, task in script["model_dict"].items()}
    left, right = (model.get_descriptor() for model in models.values())
    right.load_state_dict(left.state_dict())
    state = TaskModels(models, script)
    _generate_random_data_dir("data", [0, 1, 2, 0, 1, 2], nframes=2, seed=19)
    target = _make_multitask_config(descriptor, data_dir="data")
    target["model"]["shared_dict"]["my_type_map"] = ["H", "O", "C"]
    first, second = target["model"]["model_dict"].values()
    second["descriptor"] = "my_descriptor:1"

    def transfer() -> Trainer:
        source = TrainingSource("", "finetune", script, state.state_dict())
        return Trainer(*resolve_training(target, source, use_pretrain_script=True))

    # The two initializers disagree only on C, which has no source row.
    with closing(transfer()) as trainer:
        a, b = (task.model.get_descriptor() for task in trainer.tasks.values())
        assert (
            a.type_embedding.embedding_net[0].w is b.type_embedding.embedding_net[0].w
        )
    learned = right.type_embedding.embedding_net[0].w
    with torch.no_grad():
        learned[0].add_(0.5)
    with pytest.raises(ValueError, match=r"type_embedding.*w\[1\]"):
        transfer()
    first["finetune_head"] = "RANDOM"
    with closing(transfer()) as trainer:
        a, b = (task.model.get_descriptor() for task in trainer.tasks.values())
        shared = a.type_embedding.embedding_net[0].w
        assert shared is b.type_embedding.embedding_net[0].w
        torch.testing.assert_close(shared[:2], learned[[1, 0]].to(shared))


@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize("share_fitting", [True, False])
def test_finetune_shared_owner_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, share_fitting: bool
) -> None:
    """Preserve owner weights, merged new-type stats, updates and restart parity."""
    monkeypatch.chdir(tmp_path)
    descriptor = {
        **_descriptor_dpa1,
        "attn_layer": 0,
        "set_davg_zero": False,
        "precision": "float64",
    }
    probs = (0.25, 0.75)
    data_paths = []
    for seed, (name, offset) in enumerate((("A", 10.0), ("B", -4.0)), start=1):
        path = tmp_path / f"data_{name}"
        _generate_random_data_dir(
            str(path), [0, 1, 2, 0, 1, 2], nframes=3, seed=50 + seed, nfparam=1
        )
        fp = path / "set.000" / "fparam.npy"
        np.save(fp, np.load(fp) + offset)
        data_paths.append(path)

    def make_cfg(
        keys: tuple[str, str],
        *,
        type_map: list[str] | None = None,
        stat_dirs: list[Path] | None = None,
        share_descriptor: bool = True,
    ) -> dict:
        cfg = _make_multitask_config(
            descriptor, numb_steps=2, share_fitting=share_fitting
        )
        if type_map is not None:
            cfg["model"]["shared_dict"]["my_type_map"] = type_map
        fitting_opt = {"numb_fparam": 1, "precision": "float64"}
        if share_fitting:
            cfg["model"]["shared_dict"]["my_fitting"].update(
                dim_case_embd=2, **fitting_opt
            )
        template = cfg["model"]["model_dict"]["model_1"]
        if not share_fitting:
            template["fitting_net"].update(fitting_opt)
        cfg["model"]["model_dict"] = {
            key: {
                **deepcopy(template),
                **({} if share_descriptor else {"descriptor": deepcopy(descriptor)}),
                **(
                    {}
                    if share_fitting
                    else {"fitting_net": {**template["fitting_net"], "seed": 101 + i}}
                ),
            }
            for i, key in enumerate(keys)
        }
        cfg["loss_dict"] = {key: {"type": "ener"} for key in keys}
        base_data = cfg["training"]["data_dict"]["model_1"]
        cfg["training"].update(
            seed=17,
            save_freq=1,
            neighbor_graph_method="dense",
            model_prob=dict(zip(keys, probs, strict=True)),
            data_dict={
                key: (
                    {
                        "stat_file": str(stat_dirs[i]),
                        "training_data": {
                            "systems": [str(data_paths[i])],
                            "batch_size": 1,
                        },
                        "validation_data": {
                            "systems": [str(data_paths[i])],
                            "batch_size": 1,
                        },
                    }
                    if stat_dirs is not None
                    else deepcopy(base_data)
                )
                for i, key in enumerate(keys)
            },
        )
        return cfg

    # In-memory two-head source with distinct descriptor and fitting weights.
    script = resolve_training(make_cfg(("head_0", "B"), share_descriptor=False))[0][
        "model"
    ]
    if share_fitting:
        # The first source supplies a narrower descriptor and an unrelated head.
        first = script["model_dict"]["head_0"]
        first["descriptor"]["axis_neuron"] = 2
        script["model_dict"]["B"]["fitting_net"]["neuron"] = [8, 8]
    pretrained = {k: build(deepcopy(v)) for k, v in script["model_dict"].items()}
    stamp = next(
        n
        for n, p in pretrained["head_0"].get_descriptor().named_parameters()
        if p.ndim == 2
    )
    fit_stamp = next(
        n for n, _ in pretrained["head_0"].get_fitting_net().nets.named_parameters()
    )
    with torch.no_grad():
        for idx, model in enumerate(pretrained.values(), start=1):
            desc, fitting = model.get_descriptor(), model.get_fitting_net()
            desc.get_parameter(stamp).fill_(float(idx))
            mean, stddev = desc.get_stat_mean_and_stddev()
            scale = torch.tensor([0.1, 0.2], dtype=mean.dtype).view(2, 1, 1) * idx
            mean.copy_(scale.expand_as(mean))
            stddev.copy_((1.0 + scale).expand_as(stddev))
            for param in fitting.nets.parameters():
                param.fill_(0.05 * idx)
            if share_fitting:
                model.set_case_embd(idx - 1)
            fitting.fparam_avg.fill_(3.0 * idx)
            fitting.fparam_inv_std.fill_(0.5 * idx)
    source = TrainingSource(
        "", "finetune", script, TaskModels(pretrained, script).state_dict()
    )

    # Two different initial values cannot occupy the same parameter.
    if not share_fitting:
        for order in (("head_0", "B"), ("B", "head_0")):
            stat_dirs = [tmp_path / f"stat_{order[0]}_{key}" for key in order]
            cfg = make_cfg(order, type_map=["H", "O", "C"], stat_dirs=stat_dirs)
            with pytest.raises(ValueError, match=r"B.*descriptor.*head_0.*descriptor"):
                Trainer(*resolve_training(cfg, source, use_pretrain_script=True))

    # New task A before inherited B keeps task order ["A", "B"] and binds shared weights to B.
    ab_stats = [tmp_path / f"stat_ab_{key}" for key in ("A", "B")]
    resolved, bindings = resolve_training(
        make_cfg(("A", "B"), type_map=["H", "O", "C"], stat_dirs=ab_stats),
        source,
        use_pretrain_script=True,
    )
    trainer = Trainer(deepcopy(resolved), bindings)
    try:
        assert list(trainer.tasks) == ["A", "B"]
        first, second = (
            trainer.tasks[key].model.get_descriptor() for key in ("A", "B")
        )
        param = first.get_parameter(stamp)
        assert param is second.get_parameter(stamp)
        expected_desc = pretrained["B"].get_descriptor()
        torch.testing.assert_close(
            param, expected_desc.get_parameter(stamp).to(param.device), rtol=0, atol=0
        )
        mean, stddev = first.get_stat_mean_and_stddev()
        other_mean, other_std = second.get_stat_mean_and_stddev()
        assert mean is other_mean and stddev is other_std
        src_mean, src_std = expected_desc.get_stat_mean_and_stddev()
        # Target ["H", "O", "C"] remaps pretrained ["O", "H"] rows [1, 0] -> [0, 1].
        torch.testing.assert_close(
            mean[:2], src_mean[[1, 0]].to(mean.device), rtol=0, atol=0
        )
        torch.testing.assert_close(
            stddev[:2], src_std[[1, 0]].to(stddev.device), rtol=0, atol=0
        )
        c_mean, c_std = _pooled_env_stat(ab_stats, probs, type_index=2)
        torch.testing.assert_close(
            mean[2], torch.broadcast_to(mean.new_tensor(c_mean), mean[2].shape)
        )
        torch.testing.assert_close(
            stddev[2], torch.broadcast_to(stddev.new_tensor(c_std), stddev[2].shape)
        )

        fit_a, fit_b = (trainer.tasks[k].model.get_fitting_net() for k in ("A", "B"))
        expected_fit = pretrained["B"].get_fitting_net()
        for name, param in fit_b.nets.named_parameters():
            other = fit_a.nets.get_parameter(name)
            assert (other is param) == share_fitting
            torch.testing.assert_close(
                param, expected_fit.nets.get_parameter(name).to(DEVICE), rtol=0, atol=0
            )
            assert share_fitting or not torch.equal(other, param)
        torch.testing.assert_close(
            fit_b.fparam_avg, expected_fit.fparam_avg.to(DEVICE), rtol=0, atol=0
        )
        assert (fit_a.fparam_avg is fit_b.fparam_avg) == share_fitting
        assert fit_a.dim_descrpt == fit_b.dim_descrpt == expected_fit.dim_descrpt
        if share_fitting:
            torch.testing.assert_close(
                fit_a.case_embd, fit_a.case_embd.new_tensor([1.0, 0.0])
            )
            torch.testing.assert_close(
                fit_b.case_embd, fit_b.case_embd.new_tensor([0.0, 1.0])
            )
        else:
            assert not torch.allclose(fit_a.fparam_avg, fit_b.fparam_avg)

        # With seed=17 and probs=(0.25, 0.75), step 0 updates B and step 1 updates A.
        trainer.run()
        expected_tensors = {
            k: v.detach().clone()
            for k, v in trainer.wrapper.state_dict().items()
            if torch.is_tensor(v)
        }
        expected_opt = deepcopy(trainer.optimizer.state_dict())
    finally:
        trainer.close()

    ckpt1 = tmp_path / "model.ckpt-1.pt"
    saved = checkpoint.read(ckpt1, include_progress=True)
    # Step 1 (task A) moves shared descriptor and A's fitting; B's fitting moves iff shared.
    desc_key = f"model.A.atomic_model.descriptor.{stamp}"
    fit_a_key = f"model.A.atomic_model.fitting_net.nets.{fit_stamp}"
    fit_b_key = f"model.B.atomic_model.fitting_net.nets.{fit_stamp}"
    assert not torch.equal(expected_tensors[desc_key].cpu(), saved.state[desc_key])
    assert not torch.equal(expected_tensors[fit_a_key].cpu(), saved.state[fit_a_key])
    assert (
        not torch.equal(expected_tensors[fit_b_key].cpu(), saved.state[fit_b_key])
    ) == share_fitting

    slots = saved.progress["optimizer_parameters"]
    cross = [
        (names, list(dict.fromkeys(n.split(".")[1] for n in names)))
        for names, _ in slots
        if len({n.split(".")[1] for n in names}) > 1
    ]
    assert cross and all(tasks == ["A", "B"] for _, tasks in cross)
    assert any(".descriptor." in names[0] for names, _ in cross)
    assert any(".fitting_net." in names[0] for names, _ in cross) == share_fitting

    expanded = deepcopy(resolved)
    expanded["model"].pop("shared_dict", None)
    restart_cases = [("expanded", ckpt1)]
    if share_fitting:
        legacy_ckpt = tmp_path / "legacy_first_link.pt"
        legacy = torch.load(ckpt1, map_location="cpu", weights_only=True)
        for group in legacy["model"]["_extra_state"]["shared_links"].values():
            group["links"] = list(reversed(group["links"]))
        torch.save(legacy, legacy_ckpt)
        restart_cases.append(("legacy_first_link", legacy_ckpt))

    for label, path in restart_cases:
        workdir = tmp_path / f"restart_{label}"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        resumed = Trainer(
            *resolve_training(
                deepcopy(expanded), TrainingSource.load(restart_model=str(path))
            )
        )
        try:
            assert list(resumed.tasks) == ["A", "B"], label
            assert optimizer_parameters(resumed.wrapper) == slots, label
            desc_a, desc_b = (
                resumed.tasks[k].model.get_descriptor() for k in ("A", "B")
            )
            assert desc_a.get_parameter(stamp) is desc_b.get_parameter(stamp), label
            assert (
                desc_a.get_stat_mean_and_stddev()[0]
                is desc_b.get_stat_mean_and_stddev()[0]
            ), label
            assert (
                desc_a.get_stat_mean_and_stddev()[1]
                is desc_b.get_stat_mean_and_stddev()[1]
            ), label
            fit_a, fit_b = (
                resumed.tasks[k].model.get_fitting_net() for k in ("A", "B")
            )
            assert (
                next(fit_a.nets.parameters()) is next(fit_b.nets.parameters())
            ) == share_fitting, label
            assert (fit_a.fparam_avg is fit_b.fparam_avg) == share_fitting, label
            resumed.run()
            actual = resumed.wrapper.state_dict()
            actual_tensors = {k: actual[k] for k in expected_tensors}
            torch.testing.assert_close(
                actual_tensors, expected_tensors, rtol=1e-10, atol=1e-10
            )
            torch.testing.assert_close(
                resumed.optimizer.state_dict()["state"],
                expected_opt["state"],
                rtol=1e-10,
                atol=1e-10,
            )
        finally:
            resumed.close()


def test_shared_capacity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pool counts before collecting moments, independent of the first task."""
    from ...cases.data.columns import (
        write_system,
    )

    monkeypatch.chdir(tmp_path)
    for key, count, step in (("a", 3, 0.6), ("b", 7, 0.4), ("c", 3, 0.85)):
        coord = np.zeros((1, count, 3))
        coord[0, :, 0] = np.arange(count) * step
        write_system(
            Path(key),
            np.zeros(count, dtype=int),
            [{"coord": coord.reshape(1, -1), "energy": np.zeros(1)}],
        )
        Path(key, "nopbc").touch()

    def evaluate(order: str, sel: list[int] | str) -> list[torch.Tensor]:
        config = _make_multitask_config(
            {
                "type": "se_e2_r",
                "sel": sel,
                "rcut": 3.0,
                "rcut_smth": 0.5,
                "neuron": [4, 8],
                "seed": 1,
            }
        )
        model = config["model"]
        model["shared_dict"]["my_type_map"] = ["H"]
        branch = model["model_dict"]["model_1"]
        branch["fitting_net"] = {"neuron": [8, 8], "seed": 1}
        model["model_dict"] = dict.fromkeys(order, branch)
        config["loss_dict"] = {key: {"type": "ener"} for key in order}
        config["training"].update(
            model_prob=dict.fromkeys(order, 1 / len(order)),
            data_dict={
                key: {"training_data": {"systems": [key], "batch_size": 1}}
                for key in order
            },
        )
        resolved, bindings = resolve_training(config)
        with closing(Trainer(resolved, bindings)) as trainer:
            from deepmd.train.input import (
                resolved_input,
            )

            saved = resolved_input(resolved, bindings.shared_links)
            assert saved["model"]["shared_dict"]["my_descriptor"]["sel"] == [8]
            target = trainer.tasks["a"].model
            base = target.get_descriptor()
            for task in trainer.tasks.values():
                descriptor = task.model.get_descriptor()
                assert descriptor.get_sel() == [8]
                assert descriptor.davg is base.davg and descriptor.dstd is base.dstd
            prediction = target(
                torch.tensor(
                    [[[0.0, 0, 0], [0.6, 0, 0], [1.2, 0, 0]]],
                    dtype=torch.float64,
                    device=DEVICE,
                ),
                torch.zeros((1, 3), dtype=torch.long, device=DEVICE),
            )
            return [base.davg, base.dstd, prediction["energy"], prediction["force"]]

    reference = evaluate("abc", [8])
    for order in ("abc", "bac"):
        torch.testing.assert_close(evaluate(order, "auto"), reference)


def test_shared_network_case_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared readout has a single optimizer slot per weight and 24 private codes."""
    monkeypatch.chdir(tmp_path)
    _generate_random_data_dir("water", [0, 1, 1], 2, 42)
    config = _make_multitask_config(_descriptor_se_e2_a, "water", 1, share_fitting=True)
    names = [f"case_{index:02}" for index in reversed(range(24))]
    model = config["model"]
    model["shared_dict"]["my_fitting"]["dim_case_embd"] = len(names)
    model["model_dict"] = {
        key: deepcopy(model["model_dict"]["model_1"]) for key in names
    }
    config["loss_dict"] = {key: {"type": "ener"} for key in names}
    config["training"].update(
        model_prob=dict.fromkeys(names, 1 / len(names)),
        data_dict={
            key: {"training_data": {"systems": ["water"], "batch_size": 1}}
            for key in names
        },
    )
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        assert trainer.train_step(trainer.tasks[names[0]], 0).step_applied
        heads = [trainer.tasks[key].model.get_fitting_net() for key in sorted(names)]
        codes = torch.stack([head.case_embd.reshape(-1) for head in heads])
        torch.testing.assert_close(
            codes, torch.eye(len(names), device=codes.device, dtype=codes.dtype)
        )
        assert len({id(head.case_embd) for head in heads}) == len(names)
        for weights in zip(*(head.parameters() for head in heads), strict=True):
            assert len(set(weights)) == 1
            assert weights[0] in trainer.optimizer.state
