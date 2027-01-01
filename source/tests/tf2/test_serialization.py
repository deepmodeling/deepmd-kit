# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorFlow 2 backend serialization contracts."""

import os
from pathlib import (
    Path,
)

import numpy as np
import pytest

if os.environ.get("DP_TEST_TF2_ONLY") != "1":
    pytest.skip(
        "TF2 tests require DP_TEST_TF2_ONLY=1",
        allow_module_level=True,
    )

from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
)
from deepmd.tf2.env import (
    tf,
)
from deepmd.tf2.model.base_model import (
    BaseModel,
)
from deepmd.tf2.train.trainer import (
    Trainer,
)
from deepmd.tf2.utils.finetune import (
    get_finetune_rules,
)
from deepmd.tf2.utils.multi_task import (
    preprocess_shared_params,
)
from deepmd.tf2.utils.serialization import (
    serialize_from_file,
)
from source.tests.common.stat_file import (
    energy_model_params,
    energy_stat_sample,
)


def _write_energy_system(system: Path, *, distance: float | None = None) -> None:
    frames = system / "set.000"
    frames.mkdir(parents=True)
    (system / "type.raw").write_text("0 1\n")
    (system / "type_map.raw").write_text("O H\n")
    (system / "nopbc").touch()
    sample = energy_stat_sample()[0]
    if distance is not None:
        sample["coord"][:, 1, 0] = distance
    for key in ("coord", "energy", "fparam", "aparam"):
        np.save(frames / f"{key}.npy", sample[key].reshape(2, -1))


def test_checkpoint_prefix_selects_matching_weights_and_history(tmp_path: Path) -> None:
    """Restart and portable export read the same step from a multi-step directory."""
    system = tmp_path / "data"
    _write_energy_system(system)
    sample = energy_stat_sample()[0]
    config = {
        "model": {**energy_model_params(), "data_stat_nbatch": 1},
        "training": {"numb_steps": 3, "save_ckpt": str(tmp_path / "model")},
        "learning_rate": {"start_lr": 0.001, "stop_lr": 1e-5, "decay_steps": 1},
        "loss": {"start_pref_f": 0.0, "limit_pref_f": 0.0},
    }

    def trainer_at(prefix: str | None) -> Trainer:
        data = DeepmdDataSystem([str(system)], batch_size=1, test_size=1)
        return Trainer(config, data, restart_model=prefix)

    def energy(model: BaseModel) -> np.ndarray:
        result = model.call(
            sample["coord"],
            tf.constant([[0, 1], [0, 1]], dtype=tf.int32),
            fparam=sample["fparam"],
            aparam=sample["aparam"],
        )
        return np.asarray(result["energy"])

    trainer = trainer_at(None)
    weight = trainer.model.trainable_variables[0]
    next_coord = {}
    energies = {}
    for step in (1, 2):
        weight.assign(tf.ones_like(weight) * step)
        trainer.model.min_nbor_dist = float(step)
        trainer.model.set_out_bias(trainer.model.get_out_bias() + 1.0)
        energies[step] = energy(trainer.model)
        trainer.full_validation_state = {
            "full_validation_symm_virial": True,
            "full_validation_best_step": step,
        }
        trainer.save_checkpoint(step)
        inputs, _, _ = trainer.get_data(is_train=True, task_key=DEFAULT_TASK_KEY)
        next_coord[step] = inputs["coord"].numpy()

    assert len(trainer.checkpoint_manager.checkpoints) == 2
    for step, prefix in enumerate(trainer.checkpoint_manager.checkpoints, start=1):
        restored = trainer_at(prefix)
        assert restored.start_step == step
        assert restored.model.get_min_nbor_dist() == step
        np.testing.assert_allclose(energy(restored.model), energies[step])
        assert restored.full_validation_state == {
            "full_validation_symm_virial": True,
            "full_validation_best_step": step,
        }
        inputs, _, _ = restored.get_data(is_train=True, task_key=DEFAULT_TASK_KEY)
        np.testing.assert_array_equal(inputs["coord"].numpy(), next_coord[step])
        record = serialize_from_file(prefix)
        assert record["lower_input_kind"] == "nlist"
        assert record["@variables"]["current_step"] == step
        assert record["min_nbor_dist"] == step
        assert record["full_validation"] == restored.full_validation_state
        model = BaseModel.deserialize(record["model"])
        np.testing.assert_array_equal(model.trainable_variables[0].numpy(), step)
        np.testing.assert_allclose(energy(model), energies[step])

    best = tmp_path / "best.tf2"
    trainer._save_full_validation_checkpoint(
        best, lr=0.001, step=1, validation_state={"full_validation_best_step": 1}
    )
    assert int(trainer.step.numpy()) == 2
    assert trainer.full_validation_state["full_validation_best_step"] == 2
    saved = serialize_from_file(str(best))
    assert saved["full_validation"]["full_validation_best_step"] == 1

    incomplete = tf.train.Checkpoint(step=trainer.step).save(
        str(tmp_path / "model.tf2" / "incomplete")
    )
    with pytest.raises(AssertionError):
        serialize_from_file(incomplete)


def test_full_validation_publishes_ranked_checkpoints(tmp_path: Path) -> None:
    """Rank changes preserve each manager's relative checkpoint prefix."""
    system = tmp_path / "data"
    _write_energy_system(system)
    best = tmp_path / "best"
    best.mkdir()
    foreign = best / "best.ckpt-7.t-1.tf2"
    foreign.mkdir()
    (foreign / "checkpoint").write_text("unrelated")
    unrelated = best / "best.ckpt-8.t-1.tf2"
    unrelated.write_text("user file")
    config = {
        "model": {**energy_model_params(), "data_stat_nbatch": 1},
        "training": {"numb_steps": 3, "save_ckpt": str(tmp_path / "model")},
        "learning_rate": {"start_lr": 0.001, "stop_lr": 1e-5, "decay_steps": 1},
        "loss": {"start_pref_f": 0.0, "limit_pref_f": 0.0},
        "validating": {
            "full_validation": True,
            "full_val_start": 0.0,
            "validation_freq": 1,
            "full_val_file": str(tmp_path / "val.log"),
            "save_best": True,
            "save_best_dir": str(best),
            "max_best_ckpt": 2,
        },
    }

    def data() -> DeepmdDataSystem:
        return DeepmdDataSystem([str(system)], batch_size=1, test_size=1)

    trainer = Trainer(config, data(), validation_data=data())
    # Equal scores favor earlier steps. Step 2 changes rank, step 3 drops
    # out of the window and the repeated step 1 replaces its own directory.
    for step in (3, 2, 1, 1):
        trainer.run_full_validation(
            step=step - 1, display_step=step, learning_rate=0.001
        )
    first = best / "best.ckpt-1.t-1.tf2"
    second = best / "best.ckpt-2.t-2.tf2"
    assert set(best.iterdir()) == {first, second, foreign, unrelated}
    for step, path in enumerate((first, second), start=1):
        saved = serialize_from_file(str(path))
        assert saved["@variables"]["current_step"] == step
    assert (foreign / "checkpoint").read_text() == "unrelated"
    assert unrelated.read_text() == "user file"


def test_shared_fitting_keeps_task_case_codes(tmp_path: Path) -> None:
    """A shared fitting preserves task codes through restart and fine-tuning."""
    keys = ("zeta", "alpha")
    _write_energy_system(tmp_path / "zeta", distance=1.0)
    _write_energy_system(tmp_path / "alpha", distance=2.0)
    params = energy_model_params()
    params["descriptor"].update(type="dpa1", sel=1, attn_layer=0, set_davg_zero=False)
    params["fitting_net"]["dim_case_embd"] = 2
    model, links = preprocess_shared_params(
        {
            "shared_dict": params,
            "model_dict": {
                key: {**{name: name for name in params}, "data_stat_nbatch": 1}
                for key in keys
            },
        }
    )
    config = {
        "model": model,
        "training": {
            "numb_steps": 2,
            "data_dict": {key: {} for key in keys},
            "model_prob": {"zeta": 0.25, "alpha": 0.75},
            "save_ckpt": str(tmp_path / "model"),
        },
        "learning_rate": {"start_lr": 0.001, "stop_lr": 1e-5, "decay_steps": 1},
        "loss_dict": {key: {"start_pref_f": 0.0, "limit_pref_f": 0.0} for key in keys},
    }

    def data() -> dict[str, DeepmdDataSystem]:
        return {
            key: DeepmdDataSystem([str(tmp_path / key)], batch_size=2, test_size=1)
            for key in keys
        }

    trainer = Trainer(config, data(), shared_links=links)
    zeta, alpha = (trainer.models[key] for key in keys)
    assert zeta.get_descriptor() is alpha.get_descriptor()
    # The radial channel contains 1/r for a single neighbor inside rcut_smth.
    mean, std = zeta.get_descriptor().get_stat_mean_and_stddev()
    np.testing.assert_allclose(np.asarray(mean)[..., 0], 0.625)
    np.testing.assert_allclose(np.asarray(std)[..., 0], np.sqrt(3 / 64))
    np.testing.assert_array_equal(zeta.get_fitting_net().case_embd, [0, 1])
    np.testing.assert_array_equal(alpha.get_fitting_net().case_embd, [1, 0])
    zeta.set_case_embd(0)
    alpha.set_case_embd(1)
    trainer.save_checkpoint(1)
    prefix = trainer.checkpoint_manager.latest_checkpoint
    restored = Trainer(config, data(), restart_model=prefix)
    with pytest.raises(ValueError, match="sharing"):
        Trainer(config, data(), restart_model=prefix, shared_links={})

    # The initial code for alpha occupies the column that zeta inherits.
    model["model_dict"]["alpha"]["finetune_head"] = "RANDOM"
    target, rules = get_finetune_rules(prefix, model)
    finetuned = Trainer(
        {**config, "model": target},
        data(),
        finetune_model=prefix,
        finetune_links=rules,
        shared_links=links,
    )
    for run in (restored, finetuned):
        first, second = (run.models[key].get_fitting_net() for key in keys)
        assert first.nets is second.nets
        np.testing.assert_array_equal(first.case_embd, [1, 0])
        np.testing.assert_array_equal(second.case_embd, [0, 1])


def test_empty_checkpoint_directory_is_not_a_checkpoint_prefix(tmp_path: Path) -> None:
    prefix = tmp_path / "model"
    directory = tmp_path / "model.tf2"
    directory.mkdir()
    prefix.touch()
    for path in (prefix, directory):
        with pytest.raises(FileNotFoundError, match="Cannot find TF2 checkpoint"):
            serialize_from_file(str(path))
