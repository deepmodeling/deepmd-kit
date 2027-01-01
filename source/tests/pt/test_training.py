# SPDX-License-Identifier: LGPL-3.0-or-later
import functools
import json
import os
import platform
import shutil
import signal
import tempfile
import unittest
import warnings
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
    TypeVar,
    cast,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.config.compat import (
    convert_optimizer_v31_to_v32,
    update_deepmd_input,
)
from deepmd.config.multi_task import (
    cascade_top_level_defaults,
)
from deepmd.config.presets import (
    PERIODIC_TABLE,
    expand_model_preset,
)
from deepmd.dpmodel.train.ema import (
    EMA_CHECKPOINT_KEY,
)
from deepmd.pt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt.entrypoints.main import train as train_entry
from deepmd.pt.train.training import (
    Trainer,
    all_ranks_have_valid_frames,
)
from deepmd.pt.utils.finetune import (
    get_finetune_rules,
)
from deepmd.pt.utils.multi_task import (
    preprocess_shared_params,
)
from deepmd.pt.utils.stat import (
    make_stat_input,
    select_batch_frames,
)
from deepmd.pt_expt.train.multi_task import (
    preprocess_shared_params as preprocess_shared_params_pt_expt,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .model.test_permutation import (
    model_dos,
    model_dpa1,
    model_dpa2,
    model_se_e2_a,
    model_zbl,
)

_F = TypeVar("_F", bound=Callable[..., Any])


def _training_timeout(seconds: int) -> Callable[[_F], _F]:
    """Limit real training tests on platforms that support SIGALRM."""

    def decorate(func: _F) -> _F:
        if not hasattr(signal, "SIGALRM"):
            return func

        @functools.wraps(func)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            def raise_timeout(signum: int, frame: Any) -> None:
                raise TimeoutError(f"training test exceeded {seconds} seconds")

            previous_handler = signal.signal(signal.SIGALRM, raise_timeout)
            signal.alarm(seconds)
            try:
                return func(*args, **kwargs)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous_handler)

        return cast("_F", wrapped)

    return decorate


TRAINING_TEST_TIMEOUT = _training_timeout(60)


class TestStatisticsFrameFiltering(unittest.TestCase):
    """Verify statistics use the training minimum-distance frame semantics."""

    def test_min_pair_dist_filters_every_frame_aligned_tensor(self) -> None:
        # The field holds margins against each frame's own pair thresholds, so
        # the verdict is a comparison against one. Both margins clear the
        # configured window radius of 0.8, which is therefore no threshold of
        # its own: a filter that compared against it would keep both frames.
        batch = {
            "coord": torch.arange(18, dtype=torch.float64, device="cpu").reshape(
                2, 3, 3
            ),
            "atype": torch.tensor(
                [[0, 0, 1], [0, 1, 1]], dtype=torch.long, device="cpu"
            ),
            "energy": torch.tensor(
                [[1000.0], [2.0]], dtype=torch.float64, device="cpu"
            ),
            "natoms": torch.tensor([[3, 3, 2, 1], [3, 3, 1, 2]], device="cpu"),
            "pair_margin": torch.tensor(
                [[0.9], [1.2]], dtype=torch.float64, device="cpu"
            ),
            "find_pair_margin": np.float32(1.0),
            "fid": ["rejected", "accepted"],
            "find_energy": np.float32(1.0),
        }
        filtered_batch = select_batch_frames(
            batch,
            torch.tensor([False, True], device="cpu"),
        )
        self.assertEqual(filtered_batch["fid"], ["accepted"])
        sampled = make_stat_input(
            [object()],
            [[batch]],
            nbatches=1,
            min_pair_dist=0.8,
        )

        self.assertEqual(sampled[0]["coord"].shape[0], 1)
        self.assertEqual(sampled[0]["atype"].shape[0], 1)
        self.assertEqual(sampled[0]["natoms"].shape[0], 1)
        torch.testing.assert_close(
            sampled[0]["energy"].cpu(),
            torch.tensor([[2.0]], dtype=torch.float64, device="cpu"),
        )

    def test_min_pair_dist_skips_system_without_valid_frames(self) -> None:
        # The only frame falls short of a margin of one while still clearing
        # the configured window radius, so a filter reading that radius as a
        # threshold would keep the system instead of skipping it.
        batch = {
            "coord": torch.zeros(1, 2, 3, device="cpu"),
            "atype": torch.zeros(1, 2, dtype=torch.long, device="cpu"),
            "energy": torch.zeros(1, 1, device="cpu"),
            "natoms": torch.tensor([[2, 2, 2]], device="cpu"),
            "pair_margin": torch.tensor([[0.9]], device="cpu"),
            "find_pair_margin": np.float32(1.0),
            "find_energy": np.float32(1.0),
        }
        sampled = make_stat_input(
            [object()],
            [[batch]],
            nbatches=1,
            min_pair_dist=0.8,
        )
        self.assertEqual(sampled, [])

    def test_distributed_filter_skips_when_any_rank_is_empty(self) -> None:
        """The global MIN decision prevents invalid fallback frames."""

        def mark_remote_rank_empty(
            valid_flag: torch.Tensor,
            op: Any,
            group: Any,
        ) -> None:
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            self.assertFalse(valid_flag.is_cuda)
            valid_flag.zero_()

        # The agreement travels over a dedicated CPU process group, which only
        # exists once distributed training is initialized; stubbing the lookup
        # keeps the MIN decision itself under test without a live group.
        with (
            patch(
                "deepmd.pt.train.training.dist.all_reduce",
                side_effect=mark_remote_rank_empty,
            ),
            patch("deepmd.pt.train.training._validity_group", return_value=None),
        ):
            self.assertFalse(all_ranks_have_valid_frames(local_has_valid=True))


def _training_config(
    model: dict | None,
    input_file: str = "water/se_atten.json",
    systems: tuple[str, ...] = ("water/data/data_0",),
) -> dict:
    root = Path(__file__).parent
    with (root / input_file).open() as f:
        config = convert_optimizer_v31_to_v32(json.load(f), warning=False)
    if model is not None:
        config["model"] = deepcopy(model)
    config["model"]["data_stat_nbatch"] = 2
    training = config["training"]
    for split in ("training_data", "validation_data"):
        training[split]["systems"] = [str(root / system) for system in systems]
    training.update(numb_steps=1, save_freq=1)
    return config


def _check_training(config: dict) -> Trainer:
    """Train, restore from the model script, and verify frozen parameters."""
    source = get_trainer(deepcopy(config))
    source.run()
    checkpoint = source.save_ckpt + ".pt"
    trained = source.wrapper.model.state_dict()

    # Both scripts must select the same weights before taking a fine-tuning step.
    model, links = get_finetune_rules(checkpoint, config["model"])
    empty = dict(config["model"], descriptor={}, fitting_net={})
    recovered, recovered_links = get_finetune_rules(checkpoint, empty)
    assert recovered == model
    for rule in (links["Default"], recovered_links["Default"]):
        assert rule.get_model_branch() == "Default"
        assert not rule.get_random_fitting()
    target = deepcopy(config)
    target["model"] = recovered
    target["training"]["save_ckpt"] = "restored"
    restored = get_trainer(
        target, finetune_model=checkpoint, finetune_links=recovered_links
    )
    state = restored.wrapper.model.state_dict()
    assert state.keys() == trained.keys()
    for key, value in state.items():
        if "out_bias" not in key and "out_std" not in key:
            torch.testing.assert_close(value, trained[key])
    restored.run()

    # DOS and polar losses need a trainable descriptor for backpropagation.
    fixed = deepcopy(config)
    fitting = fixed["model"]["fitting_net"]
    free_descriptor = fitting.get("type") in ("dos", "polar")
    fixed["model"]["descriptor"]["trainable"] = free_descriptor
    fitting["trainable"] = False
    fixed["training"]["save_ckpt"] = "frozen"
    frozen = get_trainer(fixed)
    module = frozen.model.get_fitting_net() if free_descriptor else frozen.model
    before = deepcopy(module.state_dict())
    frozen.run()
    torch.testing.assert_close(module.state_dict(), before)
    return source


def _check_random_fitting(source: Trainer, config: dict) -> None:
    """Transfer the descriptor and input statistics without the fitted weights."""
    checkpoint = source.save_ckpt + ".pt"
    target = deepcopy(config)
    target["model"], links = get_finetune_rules(
        checkpoint, target["model"], model_branch="RANDOM"
    )
    target["training"]["save_ckpt"] = "random"
    trainer = get_trainer(target, finetune_model=checkpoint, finetune_links=links)
    trained = source.wrapper.model.state_dict()
    state = trainer.wrapper.model.state_dict()
    changed = False
    for key, value in state.items():
        if "out_bias" in key or "out_std" in key:
            continue
        if "fitting_net" in key and "fparam" not in key and "aparam" not in key:
            changed |= not torch.equal(value, trained[key])
        else:
            torch.testing.assert_close(value, trained[key])
    assert changed
    trainer.run()


class TestTraining:
    @pytest.fixture(autouse=True)
    def workspace(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)

    @pytest.mark.parametrize("model", [model_se_e2_a, model_dpa2], ids=["sea", "dpa2"])
    def test_energy(self, model: dict) -> None:
        _check_training(_training_config(model))

    def test_fparam(self, tmp_path: Path) -> None:
        system = shutil.copytree(
            Path(__file__).parent / "water/data/data_0",
            tmp_path / "water",
            ignore=shutil.ignore_patterns("fparam.npy"),
        )
        data = system / "set.000"
        # A large constant offset makes the second moment sensitive to frame order.
        energy = np.load(data / "energy.npy").astype(np.float64)
        fparam = energy - energy.mean() + 1.0
        np.save(data / "fparam.npy", fparam)
        config = _training_config(model_se_e2_a, systems=(str(system),))
        config["model"]["fitting_net"]["numb_fparam"] = 1
        # Sample every frame so recomputed normalization matches the checkpoint.
        config["model"]["data_stat_nbatch"] = 100
        source = _check_training(config)
        fitting = source.model.get_fitting_net()
        np.testing.assert_allclose(
            fitting.fparam_avg.detach().cpu().numpy(), [fparam.mean()]
        )
        np.testing.assert_allclose(
            fitting.fparam_inv_std.detach().cpu().numpy(), [1.0 / fparam.std()]
        )
        _check_random_fitting(source, config)

    def test_dos(self) -> None:
        config = _training_config(
            model_dos, "dos/input.json", ("dos/data/atomic_system",)
        )
        config["model"]["type_map"] = ["H"]
        _check_training(config)

    @pytest.mark.parametrize(
        ("head", "model"),
        [
            pytest.param("dipole", model_se_e2_a, id="dipole-sea"),
            pytest.param("dipole", model_dpa1, id="dipole-dpa1"),
            pytest.param("polar", model_se_e2_a, id="polar-sea"),
            pytest.param("polar", model_dpa2, id="polar-dpa2"),
        ],
    )
    def test_tensor(self, head: str, model: dict) -> None:
        """Exercise per-type and mixed-type fitting with atomic and global labels."""
        config = _training_config(
            model,
            "water_tensor/se_e2_a.json",
            (
                f"water_tensor/{head}/atomic_system",
                f"water_tensor/{head}/global_system",
            ),
        )
        config["model"]["atom_exclude_types"] = [1]
        fitting = config["model"]["fitting_net"]
        fitting["type"] = head
        if head == "polar":
            fitting.update(fit_diag=False, shift_diag=False)
        _check_training(config)

    def test_zbl(self) -> None:
        config = _training_config(model_zbl, "water/zbl.json")
        source = _check_training(config)
        _check_random_fitting(source, config)

    def test_dpa1_to_zbl(self) -> None:
        config = _training_config(model_dpa1)
        root = str(Path(__file__).parent / "model")
        config["training"]["training_data"].update(
            systems=root, rglob_patterns=["water/data/data_*"]
        )
        config["training"]["validation_data"].update(
            systems=root, rglob_patterns=["water/*/data_0"]
        )
        source = _check_training(config)
        training = source.training_dataloader.dataset.systems
        validation = source.validation_dataloader.dataset.systems
        assert sorted(Path(item.system).name for item in training) == [
            "data_0",
            "data_1",
        ]
        assert [Path(item.system).name for item in validation] == ["data_0"]

        checkpoint = source.save_ckpt + ".pt"
        target = _training_config(model_zbl, "water/zbl.json")
        target["model"], links = get_finetune_rules(checkpoint, target["model"])
        trainer = get_trainer(target, finetune_model=checkpoint, finetune_links=links)
        trained = source.wrapper.model.state_dict()
        for key, value in trainer.wrapper.model.state_dict().items():
            if "out_bias" in key or "out_std" in key or ".models.1." in key:
                continue
            torch.testing.assert_close(value, trained[key.replace(".models.0.", ".")])
        trainer.run()

    def test_energy_to_property(self) -> None:
        config = _training_config(model_dpa1)
        config["model"]["type_map"] = ["H", "C", "N", "O"]
        source = get_trainer(config)
        source.run()
        checkpoint = source.save_ckpt + ".pt"
        target = _training_config(None, "property/input.json", ("property/double",))
        target["model"]["descriptor"] = deepcopy(model_dpa1["descriptor"])
        target["model"], links = get_finetune_rules(
            checkpoint, target["model"], model_branch="RANDOM"
        )
        trainer = get_trainer(target, finetune_model=checkpoint, finetune_links=links)
        trained = source.wrapper.model.state_dict()
        for key, value in trainer.wrapper.model.state_dict().items():
            if "out_bias" not in key and "out_std" not in key and "fitting" not in key:
                torch.testing.assert_close(value, trained[key])
        trainer.run()

    def test_yaml_input(self) -> None:
        import yaml

        yaml_file = Path("input.yaml")
        with open(yaml_file, "w") as fp:
            yaml.safe_dump(_training_config(model_se_e2_a), fp)
        train_entry(
            input_file=str(yaml_file),
            init_model=None,
            restart=None,
            finetune=None,
            init_frz_model=None,
            model_branch="main",
            skip_neighbor_stat=True,
            output="out.json",
        )
        assert Path("out.json").exists()

    @patch("deepmd.pt.train.training.model_change_out_bias")
    def test_zero_step_with_change_bias_saves_initial_checkpoint(
        self, mocked_change_out_bias: Mock
    ) -> None:
        config = _training_config(model_se_e2_a)
        config["training"].update(numb_steps=0, change_bias_after_training=True)
        trainer = get_trainer(config)
        trainer.run()
        expected = Path(trainer.save_ckpt + "-0.pt")
        assert trainer.latest_model == expected
        assert Path(Path("checkpoint").read_text().strip()) == expected
        checkpoint = torch.load(expected, map_location="cpu", weights_only=True)
        train_infos = checkpoint["model"]["_extra_state"]["train_infos"]
        assert train_infos["step"] == 0
        assert train_infos["lr"] == 0.0
        mocked_change_out_bias.assert_not_called()


class TestModelChangeOutBiasFittingStat(unittest.TestCase):
    """Verify model_change_out_bias produces the same fitting stat as the old code path.

    The old code called compute_fitting_input_stat inside change_out_bias (make_model.py).
    The new code calls get_fitting_net().compute_input_stats() separately in
    model_change_out_bias (training.py). This test verifies they produce identical
    out_bias, fparam_avg, and fparam_inv_std.
    """

    def test_fitting_stat_consistency(self) -> None:
        import deepmd.pt.train.training as training_module
        from deepmd.pt.model.model import get_model as get_model_pt
        from deepmd.pt.model.model.ener_model import EnergyModel as EnergyModelPT
        from deepmd.pt.utils.utils import to_numpy_array as torch_to_numpy
        from deepmd.pt_expt.runtime.tensor import to_torch_tensor as numpy_to_torch
        from deepmd.utils.argcheck import model_args as model_args_fn

        # Build a model with numb_fparam=2 so fitting stat is non-trivial
        model_params = model_args_fn().normalize_value(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [20, 20],
                    "rcut_smth": 0.50,
                    "rcut": 6.00,
                    "neuron": [3, 6],
                    "resnet_dt": False,
                    "axis_neuron": 2,
                    "precision": "float64",
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [5, 5],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                    "numb_fparam": 2,
                },
            },
            trim_pattern="_*",
        )

        # Create two identical models via serialize/deserialize
        model_orig = get_model_pt(model_params)
        serialized = model_orig.serialize()
        model_a = EnergyModelPT.deserialize(deepcopy(serialized))
        model_b = EnergyModelPT.deserialize(deepcopy(serialized))

        # Build mock stat data with fparam
        nframes = 4
        natoms = 6
        coords = np.random.default_rng(42).random((nframes, natoms, 3)) * 13.0
        atype = np.array([[0, 0, 1, 1, 1, 1]] * nframes, dtype=np.int32)
        box = np.tile(
            np.eye(3, dtype=np.float64).reshape(1, 3, 3) * 13.0, (nframes, 1, 1)
        )
        natoms_data = np.array([[6, 6, 2, 4]] * nframes, dtype=np.int32)
        energy = np.array([10.0, 20.0, 15.0, 25.0]).reshape(nframes, 1)
        # fparam with varying values so mean != 0 and std != 0
        fparam = np.array(
            [[1.0, 3.0], [5.0, 7.0], [2.0, 8.0], [6.0, 4.0]], dtype=np.float64
        )

        merged = [
            {
                "coord": numpy_to_torch(coords),
                "atype": numpy_to_torch(atype),
                "atype_ext": numpy_to_torch(atype),
                "box": numpy_to_torch(box),
                "natoms": numpy_to_torch(natoms_data),
                "energy": numpy_to_torch(energy),
                "find_energy": np.float32(1.0),
                "fparam": numpy_to_torch(fparam),
                "find_fparam": np.float32(1.0),
            }
        ]

        # Model A: simulate the OLD code path
        # old change_out_bias called both bias adjustment + compute_fitting_input_stat
        model_a.change_out_bias(merged, bias_adjust_mode="set-by-statistic")
        model_a.atomic_model.compute_fitting_input_stat(merged)

        # Model B: use the NEW code path via model_change_out_bias
        sample_func = lambda: merged  # noqa: E731
        training_module.model_change_out_bias(model_b, sample_func, "set-by-statistic")

        # Compare out_bias
        bias_a = torch_to_numpy(model_a.get_out_bias())
        bias_b = torch_to_numpy(model_b.get_out_bias())
        np.testing.assert_allclose(bias_a, bias_b, rtol=1e-10, atol=1e-10)

        # Compare fparam_avg and fparam_inv_std
        fit_a = model_a.get_fitting_net()
        fit_b = model_b.get_fitting_net()
        fparam_avg_a = torch_to_numpy(fit_a.fparam_avg)
        fparam_avg_b = torch_to_numpy(fit_b.fparam_avg)
        fparam_inv_std_a = torch_to_numpy(fit_a.fparam_inv_std)
        fparam_inv_std_b = torch_to_numpy(fit_b.fparam_inv_std)

        np.testing.assert_allclose(fparam_avg_a, fparam_avg_b, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            fparam_inv_std_a, fparam_inv_std_b, rtol=1e-10, atol=1e-10
        )

        # Verify non-trivial: avg should not be zeros, inv_std should not be ones
        assert not np.allclose(fparam_avg_a, 0.0), (
            "fparam_avg is still zero — stat was not computed"
        )
        assert not np.allclose(fparam_inv_std_a, 1.0), (
            "fparam_inv_std is still ones — stat was not computed"
        )


def _small_control_flow_model() -> dict:
    """Keep real energy/force training cheap for checkpoint and schedule tests."""
    model = deepcopy(model_se_e2_a)
    model["descriptor"]["neuron"] = [4, 8]
    model["descriptor"]["axis_neuron"] = 4
    model["fitting_net"]["neuron"] = [8, 8]
    # Exercise statistics on multiple batches without sampling twenty batches
    # for tests whose assertions concern training control flow, not accuracy.
    model["data_stat_nbatch"] = 2
    return model


class TestLearningRateRestart(unittest.TestCase):
    def setUp(self) -> None:
        self._cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        os.chdir(self._tmpdir.name)
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.config = convert_optimizer_v31_to_v32(self.config, warning=False)
        data_file = [str(Path(__file__).parent / "water/data/data_0")]
        self.config["training"]["training_data"]["systems"] = data_file
        self.config["training"]["validation_data"]["systems"] = data_file
        self.config["model"] = _small_control_flow_model()
        self.config["learning_rate"] = {
            "type": "wsd",
            "start_lr": 5e-4,
            "stop_lr": 1e-6,
            "warmup_steps": 2,
            "warmup_start_factor": 0.2,
            "decay_phase_ratio": 0.5,
            "decay_type": "cosine",
        }
        self.config["training"]["numb_steps"] = 3
        self.config["training"]["save_freq"] = 3
        self.config["training"]["disp_freq"] = 1
        self.config["training"]["disp_training"] = False
        self.config["training"]["time_training"] = False

    def tearDown(self) -> None:
        os.chdir(self._cwd)
        self._tmpdir.cleanup()

    def test_init_model_accepts_weights_only_checkpoint(self) -> None:
        """A published model without optimizer moments initializes a fresh run."""
        original = get_trainer(deepcopy(self.config))
        path = Path("weights_only.pt")
        torch.save({"model": original.wrapper.state_dict()}, path)
        initialized = get_trainer(deepcopy(self.config), init_model=str(path))
        self.assertEqual(initialized.start_step, 0)
        self.assertFalse(initialized.optimizer.state)
        for name, parameter in original.wrapper.named_parameters():
            torch.testing.assert_close(
                initialized.wrapper.get_parameter(name), parameter, rtol=0, atol=0
            )
        initialized.run()
        self.assertTrue(Path("model-3.pt").is_file())

    def test_restart_scheduler_matches_lr_schedule(self) -> None:
        trainer = get_trainer(deepcopy(self.config))
        trainer.run()
        restart_model = Path("model-3.pt")
        checkpoint = torch.load(restart_model, map_location="cpu", weights_only=True)
        stale_initial_lr = trainer.lr_schedule.value(0)
        for group in checkpoint["optimizer"]["param_groups"]:
            group["initial_lr"] = stale_initial_lr
        torch.save(checkpoint, restart_model)

        restart_config = deepcopy(self.config)
        restart_config["training"]["numb_steps"] = 5
        restart_trainer = get_trainer(
            restart_config,
            restart_model=str(restart_model),
        )

        np.testing.assert_allclose(
            restart_trainer.scheduler.get_last_lr()[0],
            restart_trainer.lr_schedule.value(restart_trainer.start_step),
            rtol=1e-12,
        )
        restart_trainer.run()
        np.testing.assert_allclose(
            restart_trainer.scheduler.get_last_lr()[0],
            restart_trainer.lr_schedule.value(restart_config["training"]["numb_steps"]),
            rtol=1e-12,
        )


class TestFullValidation(unittest.TestCase):
    def setUp(self) -> None:
        self._cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        os.chdir(self._tmpdir.name)
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.config = convert_optimizer_v31_to_v32(self.config, warning=False)
        data_file = [str(Path(__file__).parent / "water/data/data_0")]
        self.config["training"]["training_data"]["systems"] = data_file
        self.config["training"]["validation_data"]["systems"] = data_file
        self.config["model"] = _small_control_flow_model()
        self.config["training"]["numb_steps"] = 4
        self.config["training"]["save_freq"] = 100
        self.config["training"]["disp_training"] = False
        self.config["validating"] = {
            "full_validation": True,
            "validation_freq": 1,
            "save_best": True,
            "max_best_ckpt": 2,
            "validation_metric": "E:MAE",
            "full_val_file": "val.log",
            "full_val_start": 0.0,
        }

    def tearDown(self) -> None:
        os.chdir(self._cwd)
        self._tmpdir.cleanup()

    @TRAINING_TEST_TIMEOUT
    @patch("deepmd.pt_expt.train.validation.FullValidator.evaluate_all_systems")
    def test_full_validation_rejects_prior_nonfinite_gradient(
        self, mocked_eval
    ) -> None:
        mocked_eval.return_value = {"mae_e_per_atom": 1.0}
        for ema in (False, True):
            with self.subTest(ema=ema):
                config = deepcopy(self.config)
                config["training"]["enable_ema"] = True
                config["validating"]["full_validation"] = not ema
                config["validating"]["ema_full_validation"] = ema
                trainer = get_trainer(config)
                validator = (
                    trainer.ema_full_validator if ema else trainer.full_validator
                )
                previous_state = deepcopy(validator.state_store)
                trainer.nonfinite_grad_guard.update(
                    torch.tensor(float("nan"), device="cpu")
                )
                trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))
                with (
                    patch("torch.save", wraps=torch.save) as serialize,
                    self.assertRaisesRegex(RuntimeError, "Non-finite gradient norm"),
                ):
                    trainer.run()
                serialize.assert_not_called()
                self.assertEqual(validator.state_store, previous_state)
                self.assertEqual(validator.topk_records, [])
                self.assertEqual(list(Path(".").glob("*.pt")), [])

    @TRAINING_TEST_TIMEOUT
    @patch("deepmd.pt_expt.train.validation.FullValidator.evaluate_all_systems")
    def test_full_validation_rotates_best_checkpoint(self, mocked_eval) -> None:
        mocked_eval.side_effect = [
            {"mae_e_per_atom": 1.0},
            {"mae_e_per_atom": 2.0},
            {"mae_e_per_atom": 0.5},
            {"mae_e_per_atom": 1.5},
        ]
        Path("best.ckpt-999.t-1.pt").touch()
        trainer = get_trainer(deepcopy(self.config))
        trainer.run()

        self.assertFalse(Path("best.ckpt-999.t-1.pt").exists())
        self.assertFalse(Path("best.ckpt-1.t-1.pt").exists())
        self.assertFalse(Path("best.ckpt-2.t-1.pt").exists())
        self.assertTrue(Path("best.ckpt-3.t-1.pt").exists())
        self.assertTrue(Path("best.ckpt-1.t-2.pt").exists())
        train_infos = trainer._get_inner_module().train_infos
        self.assertEqual(
            train_infos["full_validation_topk_records"],
            [
                {"metric": 0.5, "step": 3},
                {"metric": 1.0, "step": 1},
            ],
        )
        with open("val.log") as fp:
            val_lines = [line for line in fp.readlines() if not line.startswith("#")]
        self.assertEqual(len(val_lines), 4)
        self.assertEqual(val_lines[0].split()[1], "1000.0")
        self.assertEqual(val_lines[1].split()[1], "2000.0")

    @TRAINING_TEST_TIMEOUT
    @patch("deepmd.pt_expt.train.validation.FullValidator.evaluate_all_systems")
    def test_full_validation_save_best_dir(self, mocked_eval) -> None:
        mocked_eval.side_effect = [
            {"mae_e_per_atom": 1.0},
            {"mae_e_per_atom": 2.0},
            {"mae_e_per_atom": 0.5},
            {"mae_e_per_atom": 1.5},
        ]
        config = deepcopy(self.config)
        config["validating"]["save_best_dir"] = "nested/best"
        config["validating"]["max_best_ckpt"] = 1
        trainer = get_trainer(config)
        trainer.run()

        best_dir = Path("nested/best")
        self.assertTrue(best_dir.is_dir())
        # The single best checkpoint (lowest E:MAE, at step 3) lands under
        # save_best_dir, and none is left in the working directory.
        self.assertTrue((best_dir / "best.ckpt-3.t-1.pt").is_file())
        self.assertEqual(list(Path(".").glob("best.ckpt-*.pt")), [])

    @TRAINING_TEST_TIMEOUT
    @patch("deepmd.pt_expt.train.validation.FullValidator.evaluate_all_systems")
    def test_full_validation_runs_when_start_step_is_final_step(
        self, mocked_eval
    ) -> None:
        mocked_eval.return_value = {"mae_e_per_atom": 1.0}
        config = deepcopy(self.config)
        config["validating"]["full_val_start"] = config["training"]["numb_steps"]

        trainer = get_trainer(config)
        trainer.run()

        mocked_eval.assert_called_once()
        with open("val.log") as fp:
            val_lines = [line for line in fp.readlines() if not line.startswith("#")]
        self.assertEqual(len(val_lines), 1)

    def test_full_validation_uses_normalized_defaults_in_get_trainer(self) -> None:
        config = deepcopy(self.config)
        config["validating"] = {"full_validation": True}
        normalized = normalize(update_deepmd_input(deepcopy(config), warning=False))

        trainer = get_trainer(config)

        self.assertIsNotNone(trainer.full_validator)
        assert trainer.full_validator is not None
        self.assertEqual(
            trainer.full_validator.validation_freq,
            normalized["validating"]["validation_freq"],
        )
        self.assertEqual(
            trainer.full_validator.start_step,
            int(
                normalized["training"]["numb_steps"]
                * normalized["validating"]["full_val_start"]
            ),
        )

    def test_full_validation_rejects_multitask(self) -> None:
        multitask_json = str(Path(__file__).parent / "water/multitask.json")
        with open(multitask_json) as f:
            config = json.load(f)
        data_file = [str(Path(__file__).parent / "water/data/data_0")]
        for model_key in config["training"]["data_dict"]:
            config["training"]["data_dict"][model_key]["training_data"]["systems"] = (
                data_file
            )
            config["training"]["data_dict"][model_key]["validation_data"]["systems"] = (
                data_file
            )
            config["training"]["data_dict"][model_key]["stat_file"] = (
                f"stat_files_{model_key}"
            )
        config["training"]["numb_steps"] = 1
        config["training"]["save_freq"] = 1
        config["validating"] = {
            "full_validation": True,
            "validation_freq": 1,
            "save_best": True,
            "validation_metric": "E:MAE",
            "full_val_file": "val.log",
            "full_val_start": 0.0,
        }
        config["model"], _ = preprocess_shared_params(config["model"])
        config = update_deepmd_input(config, warning=False)
        with self.assertRaisesRegex(ValueError, "multi-task"):
            normalize(config, multi_task=True)


class TestMultiTaskUtils(unittest.TestCase):
    def test_preset_type_map_with_shared_components(self) -> None:
        for preprocess, family in (
            (preprocess_shared_params, "dpa4"),
            (preprocess_shared_params_pt_expt, "dpa4"),
            (preprocess_shared_params_pt_expt, "dpa4c"),
        ):
            with self.subTest(backend=preprocess.__module__, family=family):
                model = expand_model_preset(
                    {
                        "preset": f"{family}-nano-v20260911",
                        "shared_dict": {"descriptor": {}, "fitting": {}},
                        "model_dict": {
                            key: {"descriptor": "descriptor", "fitting_net": "fitting"}
                            for key in ("a", "b")
                        },
                    }
                )
                processed, shared_links = preprocess(model)
                for branch in processed["model_dict"].values():
                    self.assertEqual(branch["type_map"], list(PERIODIC_TABLE))
                self.assertEqual(set(shared_links), {"descriptor", "fitting"})
                for shared in shared_links.values():
                    self.assertEqual(len(shared["links"]), 2)

    def test_cascade_top_level_defaults(self) -> None:
        cfg = {"foo": 1, "model_dict": {"a": {}, "b": {"foo": 2}}}
        cascade_top_level_defaults(cfg)

        self.assertEqual(cfg["model_dict"]["a"]["foo"], 1)
        self.assertEqual(cfg["model_dict"]["b"]["foo"], 2)
        self.assertNotIn("foo", cfg)

    def test_cascade_keeps_reserved_top_level_keys(self) -> None:
        cfg = {"shared_dict": {"x": 1}, "model_dict": {"a": {}}}
        cascade_top_level_defaults(cfg)

        self.assertIn("shared_dict", cfg)
        self.assertNotIn("shared_dict", cfg["model_dict"]["a"])

    def test_cascade_deepcopy_independence(self) -> None:
        cfg = {"foo": [1, 2], "model_dict": {"a": {}, "b": {}}}
        cascade_top_level_defaults(cfg)
        cfg["model_dict"]["a"]["foo"].append(99)

        self.assertEqual(cfg["model_dict"]["b"]["foo"], [1, 2])


class TestSkippedTrainingBatch(unittest.TestCase):
    def setUp(self) -> None:
        self._cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        os.chdir(self._tmpdir.name)
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.config = convert_optimizer_v31_to_v32(self.config, warning=False)
        data_file = [str(Path(__file__).parent / "water/data/data_0")]
        self.config["training"]["training_data"]["systems"] = data_file
        self.config["training"]["validation_data"]["systems"] = data_file
        self.config["model"] = _small_control_flow_model()
        self.config["training"]["numb_steps"] = 2
        self.config["training"]["save_freq"] = 2
        self.config["training"]["disp_training"] = False
        self.config["training"]["training_data"]["min_pair_dist"] = 0.1
        self.config["validating"] = {
            "full_validation": False,
            "ema_full_validation": False,
        }

    def tearDown(self) -> None:
        os.chdir(self._cwd)
        self._tmpdir.cleanup()

    def test_invalid_batch_is_retried_without_losing_a_step(self) -> None:
        trainer = get_trainer(deepcopy(self.config))
        original_get_data = trainer.get_data
        skipped = {"done": False}

        def get_data(
            is_train: bool = True, task_key: str = "Default"
        ) -> tuple[dict, dict, dict]:
            if is_train and not skipped["done"]:
                skipped["done"] = True
                return {}, {}, {}
            return original_get_data(is_train=is_train, task_key=task_key)

        trainer.get_data = get_data
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r"Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`.*",
                category=UserWarning,
            )
            trainer.run()

        self.assertTrue(skipped["done"])
        self.assertEqual(trainer.scheduler.last_epoch, 2)


class TestEMATraining(unittest.TestCase):
    def setUp(self) -> None:
        import deepmd.pt.utils.env as env_module

        self._num_workers_state = env_module.NUM_WORKERS
        self.addCleanup(setattr, env_module, "NUM_WORKERS", self._num_workers_state)
        env_module.NUM_WORKERS = 0
        self._cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        os.chdir(self._tmpdir.name)
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.config = convert_optimizer_v31_to_v32(self.config, warning=False)
        data_file = [str(Path(__file__).parent / "water/data/data_0")]
        self.config["training"]["training_data"]["systems"] = data_file
        self.config["training"]["validation_data"]["systems"] = data_file
        self.config["model"] = _small_control_flow_model()
        self.config["training"]["numb_steps"] = 4
        self.config["training"]["save_freq"] = 1
        self.config["training"]["max_ckpt_keep"] = 3
        self.config["training"]["disp_training"] = False
        self.config["training"]["enable_ema"] = True
        self.config["training"]["ema_decay"] = 0.9
        self.config["training"]["ema_ckpt_keep"] = 2
        self.config["validating"] = {
            "full_validation": False,
            "ema_full_validation": False,
            "validation_freq": 1,
            "save_best": True,
            "max_best_ckpt": 1,
            "validation_metric": "E:MAE",
            "full_val_file": "val.log",
            "full_val_start": 0.0,
        }

    def tearDown(self) -> None:
        os.chdir(self._cwd)
        self._tmpdir.cleanup()

    @TRAINING_TEST_TIMEOUT
    def test_ckpt_keep_ratio_overrides_keep_counts(self) -> None:
        config = deepcopy(self.config)
        config["training"]["ckpt_keep_ratio"] = 0.5
        trainer = get_trainer(config)
        # 4 periodic checkpoints; ceil(0.5 * 4) = 2 overrides both the regular
        # and EMA keep counts.
        self.assertEqual(trainer.ckpt_store.max_keep, 2)
        self.assertEqual(trainer.ema_ckpt_store.max_keep, 2)
        save_ckpt = trainer.save_ckpt
        ema_save_ckpt = trainer.ema_save_ckpt
        trainer.run()

        self.assertEqual(
            sorted(path.name for path in Path(".").glob(f"{save_ckpt}-*.pt")),
            [f"{save_ckpt}-3.pt", f"{save_ckpt}-4.pt"],
        )
        self.assertEqual(
            sorted(path.name for path in Path(".").glob(f"{ema_save_ckpt}-*.pt")),
            [f"{ema_save_ckpt}-3.pt", f"{ema_save_ckpt}-4.pt"],
        )

    @TRAINING_TEST_TIMEOUT
    def test_save_dir_redirects_checkpoints_with_local_symlinks(self) -> None:
        config = deepcopy(self.config)
        config["training"]["save_dir"] = "ckpt"
        trainer = get_trainer(config)
        save_ckpt = trainer.save_ckpt
        ema_save_ckpt = trainer.ema_save_ckpt
        trainer.run()

        save_dir = Path("ckpt")
        # Periodic regular/EMA checkpoints honor their keep limits inside save_dir.
        self.assertEqual(
            sorted(path.name for path in save_dir.glob(f"{save_ckpt}-*.pt")),
            [f"{save_ckpt}-2.pt", f"{save_ckpt}-3.pt", f"{save_ckpt}-4.pt"],
        )
        self.assertEqual(
            sorted(path.name for path in save_dir.glob(f"{ema_save_ckpt}-*.pt")),
            [f"{ema_save_ckpt}-3.pt", f"{ema_save_ckpt}-4.pt"],
        )
        self.assertEqual(trainer.latest_model, save_dir / f"{save_ckpt}-4.pt")

        # The latest-checkpoint alias stays in the working directory and points
        # at the newest checkpoint under save_dir; none is created inside
        # save_dir. symlink_prefix_files() copies on Windows, so the alias is a
        # content copy there rather than a symlink.
        for prefix in (save_ckpt, ema_save_ckpt):
            link = Path(f"{prefix}.pt")
            target = save_dir / f"{prefix}-4.pt"
            self.assertTrue(link.exists())
            if platform.system() == "Windows":
                self.assertEqual(link.read_bytes(), target.read_bytes())
            else:
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.resolve(), target.resolve())
        self.assertFalse((save_dir / f"{save_ckpt}.pt").exists())

        # The checkpoint pointer file stays in the working directory and points
        # at the real file under save_dir.
        self.assertEqual(
            Path(Path("checkpoint").read_text().strip()),
            save_dir / f"{save_ckpt}-4.pt",
        )

    @TRAINING_TEST_TIMEOUT
    def test_ema_checkpoint_rotation(self) -> None:
        trainer = get_trainer(deepcopy(self.config))
        ema_prefix = trainer.ema_save_ckpt
        Path(f"{ema_prefix}-999.pt").touch()
        trainer.run()

        self.assertFalse(Path(f"{ema_prefix}-999.pt").exists())
        self.assertTrue(Path(f"{ema_prefix}-3.pt").exists())
        self.assertTrue(Path(f"{ema_prefix}-4.pt").exists())
        self.assertFalse(Path(f"{ema_prefix}-2.pt").exists())
        self.assertFalse(Path("checkpoint_ema").exists())

    def test_ema_checkpoint_cleanup_removes_future_steps(self) -> None:
        trainer = get_trainer(deepcopy(self.config))
        trainer.ema_ckpt_store.max_keep = 10
        ema_prefix = trainer.ema_save_ckpt
        Path(f"{ema_prefix}-999.pt").touch()

        trainer.save_ema_model(f"{ema_prefix}-1.pt", lr=0.0, step=0)

        self.assertFalse(Path(f"{ema_prefix}-999.pt").exists())
        self.assertTrue(Path(f"{ema_prefix}-1.pt").exists())

    @TRAINING_TEST_TIMEOUT
    @patch("deepmd.pt.train.training.model_change_out_bias")
    def test_ema_checkpoint_keeps_changed_out_bias(
        self, mocked_change_out_bias
    ) -> None:
        def change_out_bias(model, sample_func, _bias_adjust_mode):
            model.set_out_bias(model.get_out_bias() + 1.0)
            return model

        mocked_change_out_bias.side_effect = change_out_bias
        config = deepcopy(self.config)
        config["training"]["numb_steps"] = 1
        config["training"]["change_bias_after_training"] = True
        trainer = get_trainer(config)
        trainer.run()

        regular_checkpoint = torch.load(
            trainer.latest_model, map_location="cpu", weights_only=True
        )
        ema_checkpoint = torch.load(
            trainer.latest_ema_model, map_location="cpu", weights_only=True
        )
        regular_out_bias = {
            key: value
            for key, value in regular_checkpoint["model"].items()
            if key.endswith("out_bias")
        }
        ema_out_bias = {
            key: value
            for key, value in ema_checkpoint["model"].items()
            if key.endswith("out_bias")
        }

        self.assertTrue(regular_out_bias)
        self.assertEqual(regular_out_bias.keys(), ema_out_bias.keys())
        for key, regular_value in regular_out_bias.items():
            torch.testing.assert_close(regular_value, ema_out_bias[key])

    def test_ema_rejects_zero_stage_2_during_normalization(self) -> None:
        config = deepcopy(self.config)
        config["training"]["zero_stage"] = 2
        config = update_deepmd_input(config, warning=False)
        with self.assertRaisesRegex(ValueError, "training.zero_stage < 2"):
            normalize(config)

    @TRAINING_TEST_TIMEOUT
    def test_restart_restores_ema_state(self) -> None:
        trainer = get_trainer(deepcopy(self.config))
        first_key = next(iter(trainer.model_ema.shadow_params))
        trainer.model_ema.shadow_params[first_key].add_(1.2345)
        trainer.model_ema.validation_state.update(
            {
                "full_validation_metric": "e:mae",
                "full_validation_topk_records": [
                    {"metric": 0.5, "step": 3},
                ],
            }
        )
        trainer.save_model("model.ckpt-0.pt", lr=0.1, step=0)

        checkpoint = torch.load(
            "model.ckpt-0.pt", map_location="cpu", weights_only=True
        )
        self.assertIn(EMA_CHECKPOINT_KEY, checkpoint)

        restarted = get_trainer(
            deepcopy(self.config),
            restart_model="model.ckpt-0.pt",
        )
        torch.testing.assert_close(
            restarted.model_ema.shadow_params[first_key],
            trainer.model_ema.shadow_params[first_key],
        )
        self.assertEqual(
            restarted.model_ema.validation_state,
            trainer.model_ema.validation_state,
        )

    @TRAINING_TEST_TIMEOUT
    def test_ema_full_validation_writes_separate_outputs(self) -> None:
        config = deepcopy(self.config)
        config["validating"]["full_validation"] = True
        config["validating"]["ema_full_validation"] = True
        trainer = get_trainer(config)
        with (
            patch.object(
                trainer.full_validator,
                "evaluate_all_systems",
                return_value={"mae_e_per_atom": 10.0},
            ),
            patch.object(
                trainer.ema_full_validator,
                "evaluate_all_systems",
                side_effect=[
                    {"mae_e_per_atom": value} for value in (1.0, 0.5, 0.75, 0.25)
                ],
            ),
        ):
            trainer.run()

        live = torch.load("best.ckpt-1.t-1.pt", weights_only=True)
        self.assertEqual(
            live[EMA_CHECKPOINT_KEY]["validation_state"][
                "full_validation_topk_records"
            ],
            [{"metric": 1.0, "step": 1}],
        )
        self.assertTrue(Path("val.log").exists())
        self.assertTrue(Path("val_ema.log").exists())
        self.assertTrue(Path("best_ema.ckpt-4.t-1.pt").exists())
        self.assertFalse(Path("best_ema.ckpt-1.t-1.pt").exists())
        train_infos = trainer._get_inner_module().train_infos
        self.assertNotIn("full_validation_ema_metric", train_infos)
        self.assertNotIn("full_validation_ema_topk_records", train_infos)
        self.assertEqual(
            trainer.model_ema.validation_state["full_validation_topk_records"],
            [{"metric": 0.25, "step": 4}],
        )

    @TRAINING_TEST_TIMEOUT
    @patch("deepmd.pt_expt.train.validation.FullValidator.evaluate_all_systems")
    def test_ema_full_validation_ignored_without_full_validation(
        self, mocked_eval
    ) -> None:
        config = deepcopy(self.config)
        config["training"]["enable_ema"] = False
        config["validating"]["full_validation"] = False
        config["validating"]["ema_full_validation"] = True
        trainer = get_trainer(config)
        trainer.run()

        mocked_eval.assert_not_called()
        self.assertFalse(Path("val.log").exists())
        self.assertFalse(Path("val_ema.log").exists())
        self.assertIsNone(trainer.model_ema)
        self.assertIsNone(trainer.ema_full_validator)


if __name__ == "__main__":
    unittest.main()
