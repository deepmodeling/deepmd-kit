# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end tests for the local JAX training entrypoint."""

import json
import os
import subprocess
import sys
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
import pytest

from deepmd.config.compat import (
    convert_optimizer_v31_to_v32,
)
from deepmd.dpmodel.stats.environment import (
    StatItem,
)
from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
    RankContext,
    TrainEntrypointOptions,
)
from deepmd.jax.entrypoints.train import (
    JAXTrainEntrypoint,
)
from deepmd.jax.env import (
    jnp,
    nnx,
)
from deepmd.jax.optimizer import (
    build_adam,
)
from deepmd.jax.train.trainer import (
    DPTrainer,
    _copy_matching_state_tree,
)
from deepmd.jax.utils.multi_task import (
    _merge_fitting_param_stats,
)
from deepmd.jax.utils.serialization import (
    _normalize_restored_state_keys,
)

MODEL_SE_E2_A = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [6, 12, 1],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [2, 4, 8],
        "resnet_dt": False,
        "axis_neuron": 2,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [4, 4, 4],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 1,
}


def test_jax_optimizer_scales_updates_with_explicit_global_lr() -> None:
    """The optimizer LR comes from the loop step, not the per-task optax count."""
    tx = build_adam()
    params = {"w": jnp.asarray(1.0)}
    grads = {"w": jnp.asarray(1.0)}
    state = tx.init(params)

    updates, state = tx.update(
        grads,
        state,
        params,
        learning_rate=jnp.asarray(0.2),
    )
    np.testing.assert_allclose(np.asarray(updates["w"]), -0.2, rtol=1e-5)

    updates, _ = tx.update(
        grads,
        state,
        params,
        learning_rate=jnp.asarray(0.05),
    )
    np.testing.assert_allclose(np.asarray(updates["w"]), -0.05, rtol=1e-5)


def _minimal_jax_multitask_config(model_params: dict) -> dict:
    return {
        "model": model_params,
        "training": {
            "numb_steps": 1,
            "data_dict": {
                "task_a": {"training_data": {}},
                "task_b": {"training_data": {}},
            },
        },
        "learning_rate": {
            "type": "exp",
            "start_lr": 0.001,
            "stop_lr": 1e-8,
            "decay_steps": 1,
        },
        "loss_dict": {
            "task_a": {},
            "task_b": {},
        },
    }


def test_jax_multitask_hessian_only_enables_requesting_branch() -> None:
    """Hessian supervision changes the output definition of the requesting head."""
    config = _minimal_jax_multitask_config(_shared_jax_model_config())
    config["loss_dict"]["task_a"].update(start_pref_h=1.0, limit_pref_h=1.0)
    trainer = DPTrainer(config)
    for key, model in trainer.models.items():
        enabled = key == "task_a"
        assert model.model_output_def()["energy"].r_hessian is enabled
        script = trainer.model_def_script["model_dict"][key]
        assert script.get("hessian_mode", False) is enabled


def _shared_jax_model_config(*, share_fitting: bool = True) -> dict:
    shared = {
        "shared_type_map": ["O", "H", "B"],
        "shared_descriptor": deepcopy(MODEL_SE_E2_A["descriptor"]),
    }
    fitting = MODEL_SE_E2_A["fitting_net"]
    if share_fitting:
        shared["shared_fitting"] = deepcopy(fitting)
    return {
        "shared_dict": shared,
        "model_dict": {
            key: {
                "type_map": "shared_type_map",
                "descriptor": "shared_descriptor",
                "fitting_net": "shared_fitting" if share_fitting else deepcopy(fitting),
                "data_stat_nbatch": 1,
            }
            for key in ("task_a", "task_b")
        },
    }


def test_jax_train_entrypoint_preprocesses_shared_dict() -> None:
    """JAX multi-task preprocessing expands shared_dict references."""
    entrypoint = JAXTrainEntrypoint()
    config = {
        "model": _shared_jax_model_config(),
        "training": {},
    }

    updated = entrypoint.preprocess_config(
        config,
        TrainEntrypointOptions(input_file="input.json"),
    )

    model_dict = updated["model"]["model_dict"]
    assert model_dict["task_a"]["type_map"] == ["O", "H", "B"]
    assert model_dict["task_b"]["descriptor"]["type"] == "se_e2_a"
    assert entrypoint.shared_links is not None
    assert set(entrypoint.shared_links) == {"shared_descriptor", "shared_fitting"}


def test_jax_train_entrypoint_keeps_multitask_without_shared_dict() -> None:
    """JAX multi-task configs without shared_dict keep the existing path."""
    entrypoint = JAXTrainEntrypoint()
    config = {
        "model": {
            "model_dict": {
                "task_a": deepcopy(MODEL_SE_E2_A),
                "task_b": deepcopy(MODEL_SE_E2_A),
            },
        },
        "training": {},
    }

    updated = entrypoint.preprocess_config(
        config,
        TrainEntrypointOptions(input_file="input.json"),
    )

    assert updated["model"]["model_dict"]["task_a"]["type_map"] == ["O", "H", "B"]
    assert entrypoint.shared_links is None


@patch("deepmd.jax.entrypoints.train.serialize_from_file")
def test_jax_train_entrypoint_preprocesses_shared_dict_after_model_replacement(
    serialize_from_file,
) -> None:
    """JAX shared links match the final model after pretrain-script replacement."""
    input_model = _shared_jax_model_config()
    input_model["shared_dict"]["shared_type_map"] = ["input"]
    script = _shared_jax_model_config(share_fitting=False)
    script.update(current_step=4, full_validation_metric="E:MAE")
    script["model_dict"]["task_a"]["hessian_mode"] = True
    serialize_from_file.return_value = {"model_def_script": script}
    entrypoint = JAXTrainEntrypoint()
    config = {"model": input_model, "training": {}}

    updated = entrypoint.preprocess_config(
        config,
        TrainEntrypointOptions(
            input_file="input.json",
            init_model="model.jax",
            use_pretrain_script=True,
        ),
    )

    assert updated["model"]["model_dict"]["task_a"]["type_map"] == ["O", "H", "B"]
    assert "current_step" not in updated["model"]
    assert "full_validation_metric" not in updated["model"]
    assert "hessian_mode" not in updated["model"]["model_dict"]["task_a"]
    assert script["model_dict"]["task_a"]["hessian_mode"]
    assert entrypoint.shared_links is not None
    assert set(entrypoint.shared_links) == {"shared_descriptor"}


def test_jax_shared_descriptor_stats_preserve_real_nnx_state() -> None:
    """Shared statistics merge keeps real JAX descriptor arrays registered."""
    trainer = DPTrainer(
        _minimal_jax_multitask_config(_shared_jax_model_config()),
    )
    sampled = [
        {
            "coord": jnp.asarray(
                [
                    [
                        [0.0, 0.0, 0.0],
                        [0.8, 0.0, 0.0],
                        [0.0, 0.8, 0.0],
                    ]
                ]
            ),
            "atype": jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
            "box": jnp.asarray([np.eye(3) * 8.0]),
        }
    ]
    descriptors = [
        trainer.models[model_key].get_descriptor() for model_key in ("task_a", "task_b")
    ]
    for descriptor in descriptors:
        descriptor.compute_input_stats(sampled)
        assert isinstance(descriptor.davg, nnx.Variable)
        assert isinstance(descriptor.dstd, nnx.Variable)

    base_count = descriptors[0].stats["r_0"].number
    link_count = descriptors[1].stats["r_0"].number
    trainer._share_model_params(resume=False)

    model_a, model_b = trainer.models["task_a"], trainer.models["task_b"]
    shared_descriptor = model_a.get_descriptor()
    assert shared_descriptor is model_b.get_descriptor()
    assert model_a.get_fitting_net() is not model_b.get_fitting_net()
    assert model_a.get_fitting_net().nets is model_b.get_fitting_net().nets
    assert isinstance(shared_descriptor.davg, nnx.Variable)
    assert isinstance(shared_descriptor.dstd, nnx.Variable)
    assert shared_descriptor.stats["r_0"].number == base_count + link_count


class _FittingWithStats:
    def __init__(self, param_stats: dict[str, list[StatItem]]) -> None:
        self.numb_fparam = len(param_stats.get("fparam", []))
        self.numb_aparam = len(param_stats.get("aparam", []))
        self.fparam_avg = jnp.asarray(np.zeros(self.numb_fparam))
        self.fparam_inv_std = jnp.asarray(np.ones(self.numb_fparam))
        self.aparam_avg = jnp.asarray(np.zeros(self.numb_aparam))
        self.aparam_inv_std = jnp.asarray(np.ones(self.numb_aparam))
        self._param_stats = param_stats

    def get_param_stats(self) -> dict[str, list[StatItem]]:
        return self._param_stats


def test_jax_shared_fitting_stats_merge_weighted_values() -> None:
    """Shared fitting merge recomputes avg and protected inverse std."""
    base = _FittingWithStats(
        {
            "fparam": [StatItem(number=2, sum=4, squared_sum=10)],
            "aparam": [StatItem(number=2, sum=4, squared_sum=8)],
        }
    )
    link = _FittingWithStats(
        {
            "fparam": [StatItem(number=4, sum=20, squared_sum=104)],
            "aparam": [StatItem(number=2, sum=4, squared_sum=8)],
        }
    )

    _merge_fitting_param_stats(
        base,
        link,
        model_prob=0.5,
        protection=0.25,
    )

    np.testing.assert_allclose(np.asarray(base.fparam_avg), [3.5])
    np.testing.assert_allclose(np.asarray(base.fparam_inv_std), [1.0 / np.sqrt(3.25)])
    np.testing.assert_allclose(np.asarray(base.aparam_avg), [2.0])
    np.testing.assert_allclose(np.asarray(base.aparam_inv_std), [4.0])
    assert base._param_stats["fparam"][0].number == 4
    assert base._param_stats["aparam"][0].number == 3


class _BiasModel(nnx.Module):
    def __init__(self, value: float) -> None:
        self.bias = nnx.Param(jnp.asarray([value]))


def _bias_sync_trainer(rank: int) -> DPTrainer:
    trainer = DPTrainer.__new__(DPTrainer)
    trainer.rank_context = RankContext(rank=rank, world_size=2)
    trainer.models = {DEFAULT_TASK_KEY: _BiasModel(0.0)}
    trainer._sample_funcs = {DEFAULT_TASK_KEY: object()}
    trainer.model_keys = [DEFAULT_TASK_KEY]
    return trainer


def test_jax_change_bias_after_training_broadcasts_chief_state() -> None:
    """Rank 0 recomputes post-training bias and broadcasts the resulting state."""
    trainer = _bias_sync_trainer(rank=0)

    def change_bias(models, *args, **kwargs) -> None:
        del args, kwargs
        nnx.update(models[DEFAULT_TASK_KEY], {"bias": jnp.asarray([3.0])})

    with (
        patch(
            "deepmd.jax.train.trainer.change_model_out_bias_by_task",
            side_effect=change_bias,
        ) as change_model_out_bias_by_task,
        patch(
            "jax.experimental.multihost_utils.broadcast_one_to_all",
            side_effect=lambda state, **kwargs: state,
        ) as broadcast_one_to_all,
    ):
        trainer._change_bias_after_training()

    change_model_out_bias_by_task.assert_called_once()
    broadcast_one_to_all.assert_called_once()
    assert broadcast_one_to_all.call_args.kwargs["is_source"] is True
    np.testing.assert_allclose(
        np.asarray(trainer.models[DEFAULT_TASK_KEY].bias.value),
        [3.0],
    )


def test_jax_change_bias_after_training_uses_broadcast_on_peer_rank() -> None:
    """Peer ranks receive rank-0 post-training bias instead of recomputing it."""
    trainer = _bias_sync_trainer(rank=1)

    with (
        patch(
            "deepmd.jax.train.trainer.change_model_out_bias_by_task",
        ) as change_model_out_bias_by_task,
        patch(
            "jax.experimental.multihost_utils.broadcast_one_to_all",
            return_value={"bias": jnp.asarray([5.0])},
        ) as broadcast_one_to_all,
    ):
        trainer._change_bias_after_training()

    change_model_out_bias_by_task.assert_not_called()
    broadcast_one_to_all.assert_called_once()
    assert broadcast_one_to_all.call_args.kwargs["is_source"] is False
    np.testing.assert_allclose(
        np.asarray(trainer.models[DEFAULT_TASK_KEY].bias.value),
        [5.0],
    )


def test_jax_statistics_failure_reaches_peer_rank() -> None:
    """Peer ranks fail before model-state synchronization when rank 0 fails."""
    trainer = _bias_sync_trainer(rank=1)
    action = Mock()

    with (
        patch(
            "jax.experimental.multihost_utils.broadcast_one_to_all",
            return_value=np.asarray(True),
        ),
        pytest.raises(RuntimeError, match="Rank 0 failed during statistics"),
    ):
        trainer._run_on_chief(action, operation="statistics initialization")

    action.assert_not_called()


def test_train_entrypoint_rejects_init_frz_model() -> None:
    options = TrainEntrypointOptions(
        input_file="input.json", init_frz_model="frozen.pb"
    )
    with pytest.raises(NotImplementedError, match="init_frz_model"):
        JAXTrainEntrypoint().run(options)


@patch("deepmd.dpmodel.train.entrypoint.get_neighbor_stat_data")
@patch("deepmd.jax.utils.update_sel.UpdateSel.get_nbor_stat")
def test_update_sel_supports_multitask(
    get_nbor_stat: Mock, _get_stat_data: Mock
) -> None:
    """Each branch has its own neighbor capacity and minimum distance."""
    get_nbor_stat.side_effect = [(0.5, [10, 20]), (0.7, [20, 10])]
    models = {
        name: {
            "type_map": ["O", "H"],
            "descriptor": {"type": "se_e2_a", "rcut": 6.0, "sel": "auto"},
        }
        for name in ("task_a", "task_b")
    }
    config = _minimal_jax_multitask_config({"model_dict": models})
    updated, distances = JAXTrainEntrypoint().update_neighbor_stat(
        config, TrainEntrypointOptions(input_file="input.json"), multi_task=True
    )
    branches = updated["model"]["model_dict"]
    assert branches["task_a"]["descriptor"]["sel"] == [12, 24]
    assert branches["task_b"]["descriptor"]["sel"] == [24, 12]
    assert distances == {"task_a": 0.5, "task_b": 0.7}
    assert all(model["descriptor"]["sel"] == "auto" for model in models.values())


class TestJAXTraining:
    @pytest.mark.cpu_ci
    def test_dense_model_trains_with_several_visible_devices(
        self, tmp_path: Path
    ) -> None:
        """The CLI trains a dense-neighbor model on one of two visible CPUs."""
        water = Path(__file__).resolve().parents[1] / "pt" / "water"
        config = json.loads((water / "se_atten.json").read_text())
        config = convert_optimizer_v31_to_v32(config, warning=False)
        config["model"] = MODEL_SE_E2_A
        training = config["training"]
        for key in ("training_data", "validation_data"):
            training[key]["systems"] = [str(water / "data" / "single")]
        training.update(numb_steps=1, disp_freq=1, save_freq=1, save_ckpt="model")
        (tmp_path / "input.json").write_text(json.dumps(config))
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        }
        proc = subprocess.run(
            [sys.executable, "-m", "deepmd", "--jax", "train", "input.json"],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (tmp_path / "out.json").is_file()
        assert (tmp_path / "checkpoint").read_text() == "model.jax"
        assert (tmp_path / "model.jax").samefile(tmp_path / "model-1.jax")
        assert np.loadtxt(tmp_path / "lcurve.out", ndmin=2)[-1, 0] == 1


def test_jax_finetune_state_copy_preserves_random_fitting_target_leaves() -> None:
    """Random fitting should copy descriptor leaves only."""
    target = {
        "descriptor": {"w": np.zeros((2,), dtype=np.float64)},
        "fitting_net": {"w": np.zeros((2,), dtype=np.float64)},
        "output": {"bias": np.zeros((1,), dtype=np.float64)},
    }
    source = {
        "descriptor": {"w": np.ones((2,), dtype=np.float64)},
        "fitting_net": {"w": np.full((2,), 2.0, dtype=np.float64)},
        "output": {"bias": np.ones((1,), dtype=np.float64)},
    }

    copied = _copy_matching_state_tree(target, source, random_fitting=True)

    np.testing.assert_array_equal(copied["descriptor"]["w"], source["descriptor"]["w"])
    np.testing.assert_array_equal(
        copied["fitting_net"]["w"], target["fitting_net"]["w"]
    )
    np.testing.assert_array_equal(copied["output"]["bias"], target["output"]["bias"])


def test_jax_finetune_state_copy_requires_matching_leaf_shape() -> None:
    """Mismatched state leaves are left unchanged."""
    target = {"descriptor": {"w": np.zeros((2,), dtype=np.float64)}}
    source = {"descriptor": {"w": np.ones((3,), dtype=np.float64)}}

    copied = _copy_matching_state_tree(target, source, random_fitting=False)

    np.testing.assert_array_equal(copied["descriptor"]["w"], target["descriptor"]["w"])


def test_jax_multitask_state_key_normalization_preserves_numeric_task_names() -> None:
    """Numeric-looking task keys are branch names, not layer indices."""
    state = {
        "models": {
            "1": {"layers": {"0": {"w": 1}}},
            "task": {"layers": {"0": {"w": 2}}},
        }
    }
    model_def_script = {"model_dict": {"1": {}, "task": {}}}

    _normalize_restored_state_keys(state, model_def_script)

    assert "1" in state["models"]
    assert 1 not in state["models"]
    assert 0 in state["models"]["1"]["layers"]
    assert 0 in state["models"]["task"]["layers"]
