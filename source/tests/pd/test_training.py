# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import shutil
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import paddle
import pytest

from deepmd.config.compat import (
    convert_optimizer_v31_to_v32,
)
from deepmd.pd.entrypoints.main import (
    get_trainer,
)
from deepmd.pd.train.training import (
    Trainer,
)
from deepmd.pd.utils.finetune import (
    get_finetune_rules,
)

from .model.test_permutation import (
    model_dpa1,
    model_dpa2,
    model_se_e2_a,
)

_WATER = Path(__file__).parent / "water/data/data_0"


def _training_config(model: dict, system: Path = _WATER) -> dict:
    with (Path(__file__).parent / "water/se_atten.json").open() as f:
        config = convert_optimizer_v31_to_v32(json.load(f), warning=False)
    config["model"] = deepcopy(model)
    config["model"]["data_stat_nbatch"] = 2
    training = config["training"]
    for split in ("training_data", "validation_data"):
        training[split]["systems"] = [str(system)]
    training.update(numb_steps=1, save_freq=1)
    return config


def _check_training(config: dict) -> Trainer:
    """Train, restore from the model script, and verify frozen parameters."""
    source = get_trainer(deepcopy(config))
    source.run()
    checkpoint = source.save_ckpt + ".pd"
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
            np.testing.assert_allclose(value.numpy(), trained[key].numpy())
    restored.run()

    fixed = deepcopy(config)
    fixed["model"]["descriptor"]["trainable"] = False
    fixed["model"]["fitting_net"]["trainable"] = False
    fixed["training"]["save_ckpt"] = "frozen"
    frozen = get_trainer(fixed)
    before = deepcopy(frozen.model.state_dict())
    frozen.run()
    after = frozen.model.state_dict()
    assert after.keys() == before.keys()
    for key, value in after.items():
        np.testing.assert_allclose(value.numpy(), before[key].numpy())
    return source


class TestTraining:
    @pytest.fixture(autouse=True)
    def workspace(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)

    @pytest.mark.parametrize(
        "model", [model_se_e2_a, model_dpa1, model_dpa2], ids=["sea", "dpa1", "dpa2"]
    )
    def test_energy(self, model: dict) -> None:
        _check_training(_training_config(model))

    def test_fparam(self, tmp_path: Path) -> None:
        system = shutil.copytree(_WATER, tmp_path / "water")
        data = system / "set.000"
        # A large constant offset makes the second moment sensitive to frame order.
        energy = np.load(data / "energy.npy").astype(np.float64)
        fparam = energy - energy.mean() + 1.0
        np.save(data / "fparam.npy", fparam)
        config = _training_config(model_se_e2_a, system)
        config["model"]["fitting_net"]["numb_fparam"] = 1
        # Sample every frame so recomputed normalization matches the checkpoint.
        config["model"]["data_stat_nbatch"] = 100
        source = _check_training(config)
        fitting = source.model.get_fitting_net()
        np.testing.assert_allclose(fitting.fparam_avg.numpy(), [fparam.mean()])
        np.testing.assert_allclose(fitting.fparam_inv_std.numpy(), [1.0 / fparam.std()])

        checkpoint = source.save_ckpt + ".pd"
        config["model"], links = get_finetune_rules(
            checkpoint, config["model"], model_branch="RANDOM"
        )
        config["training"]["save_ckpt"] = "random"
        trainer = get_trainer(config, finetune_model=checkpoint, finetune_links=links)
        trained = source.wrapper.model.state_dict()
        changed = False
        for key, value in trainer.wrapper.model.state_dict().items():
            if "out_bias" in key or "out_std" in key:
                continue
            if "fitting_net" in key and "fparam" not in key and "aparam" not in key:
                changed |= not np.array_equal(value.numpy(), trained[key].numpy())
            else:
                np.testing.assert_allclose(value.numpy(), trained[key].numpy())
        assert changed
        trainer.run()

    def test_gradient_accumulation(self) -> None:
        """The fourth backward pass triggers the first parameter update."""
        config = _training_config(model_se_e2_a)
        config["training"].update(numb_steps=4, acc_freq=4, save_freq=3)
        trainer = get_trainer(config)
        initial = {
            key: value.numpy().copy()
            for key, value in trainer.wrapper.named_parameters()
        }
        trainer.run()
        pending = paddle.load(trainer.save_ckpt + "-3.pd")["model"]
        for key, value in initial.items():
            np.testing.assert_array_equal(pending[key].numpy(), value)
        assert any(
            not np.array_equal(value.numpy(), initial[key])
            for key, value in trainer.wrapper.named_parameters()
        )

    @patch("deepmd.pd.train.training.model_change_out_bias")
    def test_zero_step_with_change_bias_saves_initial_checkpoint(
        self, mocked_change_out_bias: Mock
    ) -> None:
        config = _training_config(model_se_e2_a)
        config["training"].update(numb_steps=0, change_bias_after_training=True)
        trainer = get_trainer(config)
        trainer.run()
        expected = Path(trainer.save_ckpt + "-0.pd")
        assert trainer.latest_model == expected
        assert Path(Path("checkpoint").read_text().strip()) == expected
        checkpoint = paddle.load(str(expected))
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
        from deepmd.pd.model.model import get_model as get_model_pd
        from deepmd.pd.model.model.ener_model import EnergyModel as EnergyModelPD
        from deepmd.pd.train.training import (
            model_change_out_bias,
        )
        from deepmd.pd.utils.utils import to_numpy_array as paddle_to_numpy
        from deepmd.pd.utils.utils import to_paddle_tensor as numpy_to_paddle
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
        model_orig = get_model_pd(model_params)
        serialized = model_orig.serialize()
        model_a = EnergyModelPD.deserialize(deepcopy(serialized))
        model_b = EnergyModelPD.deserialize(deepcopy(serialized))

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
                "coord": numpy_to_paddle(coords),
                "atype": numpy_to_paddle(atype),
                "atype_ext": numpy_to_paddle(atype),
                "box": numpy_to_paddle(box),
                "natoms": numpy_to_paddle(natoms_data),
                "energy": numpy_to_paddle(energy),
                "find_energy": np.float32(1.0),
                "fparam": numpy_to_paddle(fparam),
                "find_fparam": np.float32(1.0),
            }
        ]

        # Model A: simulate the OLD code path
        # old change_out_bias called both bias adjustment + compute_fitting_input_stat
        model_a.change_out_bias(merged, bias_adjust_mode="set-by-statistic")
        model_a.atomic_model.compute_fitting_input_stat(merged)

        # Model B: use the NEW code path via model_change_out_bias
        sample_func = lambda: merged  # noqa: E731
        model_change_out_bias(model_b, sample_func, "set-by-statistic")

        # Compare out_bias
        bias_a = paddle_to_numpy(model_a.get_out_bias())
        bias_b = paddle_to_numpy(model_b.get_out_bias())
        np.testing.assert_allclose(bias_a, bias_b, rtol=1e-10, atol=1e-10)

        # Compare fparam_avg and fparam_inv_std
        fit_a = model_a.get_fitting_net()
        fit_b = model_b.get_fitting_net()
        fparam_avg_a = paddle_to_numpy(fit_a.fparam_avg)
        fparam_avg_b = paddle_to_numpy(fit_b.fparam_avg)
        fparam_inv_std_a = paddle_to_numpy(fit_a.fparam_inv_std)
        fparam_inv_std_b = paddle_to_numpy(fit_b.fparam_inv_std)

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


if __name__ == "__main__":
    unittest.main()
