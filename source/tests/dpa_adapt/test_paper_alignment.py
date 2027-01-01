# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the serialized MFT property and legacy energy configurations."""

from __future__ import (
    annotations,
)

import json
from typing import (
    ClassVar,
)

import pytest

from dpa_adapt.config.manager import (
    MFTConfigManager,
)


class _PropertyTuner:
    pretrained = "/share/DPA-3.1-3M.pt"
    aux_branch = "SPICE2"
    aux_prob = 0.5
    type_map: ClassVar[list[str]] = ["H", "C", "N", "O"]
    fitting_net_params: ClassVar[dict[str, object]] = {
        "type": "ener",
        "neuron": [240, 240, 240],
        "dim_case_embd": 31,
        "seed": 1,
    }
    downstream_task_type = "property"
    property_name = "homo"
    task_dim = 1
    intensive = True
    learning_rate = 1e-3
    stop_lr = 1e-5
    max_steps = 100000
    batch_size = "auto:32"
    seed = 42
    output_dir = "/tmp/mft_paper"
    save_freq = 500
    disp_freq = 100
    train_data = "/data/qm9"
    aux_data = "/data/spice2"
    valid_data = None


def test_mft_property_config() -> None:
    """Check the QM9 property branch and the pretrained auxiliary head."""
    manager = MFTConfigManager(_PropertyTuner())
    config = json.loads(json.dumps(manager.build()))
    models = config["model"]["model_dict"]
    assert "DOWNSTREAM" not in models
    assert models["property"]["finetune_head"] == "RANDOM"
    assert models["SPICE2"]["finetune_head"] == "SPICE2"
    for name in ("property", "SPICE2"):
        assert models[name]["fitting_net"]["dim_case_embd"] == 31

    loss = config["loss_dict"]["property"]
    assert loss["type"] == "property"
    assert loss["loss_func"] == "mse"
    assert config["loss_dict"]["SPICE2"]["type"] == "ener"

    descriptor = config["model"]["shared_dict"]["dpa3_descriptor"]
    assert descriptor["activation_function"] == "silut:3.0"
    assert descriptor["repflow"]["fix_stat_std"] == 0.3
    assert config["learning_rate"]["decay_steps"] == 1000
    assert config["training"]["gradient_max_norm"] == 5.0

    data = config["training"]["data_dict"]
    assert data["SPICE2"]["training_data"]["batch_size"] == "auto:128"
    assert data["property"]["training_data"]["batch_size"] == "auto:512"
    assert config["training"]["model_prob"] == {"SPICE2": 0.5, "property": 0.5}

    cmd = manager.build_cmd("input.json")
    assert "--model-branch" not in cmd
    assert "--finetune" in cmd


class _EnerTuner:
    """No downstream_task_type attr — legacy mp_data sensitivity-analysis
    caller. Must produce the pre-paper-alignment config exactly.
    """

    pretrained = "/share/DPA-3.1-3M.pt"
    aux_branch = "MP_traj_v024_alldata_mixu"
    aux_prob = 0.5
    type_map: ClassVar[list[str]] = ["Cu", "O"]
    fitting_net_params: ClassVar[dict[str, object]] = {
        "type": "ener",
        "neuron": [240, 240, 240],
    }
    learning_rate = 1e-3
    stop_lr = 1e-5
    max_steps = 1000
    batch_size = "auto:32"
    seed = 42
    output_dir = "/tmp/mft_ener"
    save_freq = 500
    disp_freq = 100
    train_data = "/data/downstream"
    aux_data = "/data/aux"
    valid_data = None


# The expected legacy config, frozen from the pre-2026-05-20 manager.py output.
_LEGACY_ENER_EXPECTED = {
    "model": {
        "shared_dict": {
            "dpa3_descriptor": {
                "type": "dpa3",
                "repflow": {
                    "n_dim": 128,
                    "e_dim": 64,
                    "a_dim": 32,
                    "nlayers": 16,
                    "e_rcut": 6.0,
                    "e_rcut_smth": 5.3,
                    "e_sel": 1200,
                    "a_rcut": 4.0,
                    "a_rcut_smth": 3.5,
                    "a_sel": 300,
                    "axis_neuron": 4,
                    "skip_stat": True,
                    "a_compress_rate": 1,
                    "a_compress_e_rate": 2,
                    "a_compress_use_split": True,
                    "update_angle": True,
                    "smooth_edge_update": True,
                    "use_dynamic_sel": True,
                    "sel_reduce_factor": 10.0,
                    "update_style": "res_residual",
                    "update_residual": 0.1,
                    "update_residual_init": "const",
                    "n_multi_edge_message": 1,
                    "optim_update": True,
                    "use_exp_switch": True,
                },
                "activation_function": "custom_silu:3.0",
                "precision": "float32",
                "use_tebd_bias": False,
                "concat_output_tebd": False,
                "exclude_types": [],
                "env_protection": 0.0,
                "trainable": True,
                "use_econf_tebd": False,
            },
            "type_map": ["Cu", "O"],
        },
        "model_dict": {
            "MP_traj_v024_alldata_mixu": {
                "type_map": "type_map",
                "descriptor": "dpa3_descriptor",
                "fitting_net": {"type": "ener", "neuron": [240, 240, 240]},
            },
            "DOWNSTREAM": {
                "finetune_head": "MP_traj_v024_alldata_mixu",
                "type_map": "type_map",
                "descriptor": "dpa3_descriptor",
                "fitting_net": {"type": "ener", "neuron": [240, 240, 240]},
            },
        },
    },
    "learning_rate": {
        "type": "exp",
        "start_lr": 1e-3,
        "stop_lr": 1e-5,
        "decay_steps": 5000,
    },
    "loss_dict": {
        "MP_traj_v024_alldata_mixu": {
            "type": "ener",
            "start_pref_e": 0.2,
            "limit_pref_e": 20,
            "start_pref_f": 100,
            "limit_pref_f": 60,
            "start_pref_v": 0.02,
            "limit_pref_v": 1,
        },
        "DOWNSTREAM": {
            "type": "ener",
            "start_pref_e": 0.2,
            "limit_pref_e": 20,
            "start_pref_f": 100,
            "limit_pref_f": 60,
            "start_pref_v": 0.02,
            "limit_pref_v": 1,
        },
    },
    "training": {
        "model_prob": {"MP_traj_v024_alldata_mixu": 0.5, "DOWNSTREAM": 1.0},
        "data_dict": {
            "MP_traj_v024_alldata_mixu": {
                "training_data": {"systems": ["/data/aux"], "batch_size": "auto:32"}
            },
            "DOWNSTREAM": {
                "training_data": {
                    "systems": ["/data/downstream"],
                    "batch_size": "auto:32",
                }
            },
        },
        "numb_steps": 1000,
        "save_freq": 500,
        "save_ckpt": "/tmp/mft_ener/model.ckpt",
        "disp_freq": 100,
        "seed": 42,
    },
}


@pytest.mark.parametrize("explicit", [False, True])
def test_ener_mode_byte_for_byte_unchanged(explicit: bool) -> None:
    """Legacy and explicit energy tasks preserve the same JSON key order."""
    tuner = _EnerTuner()
    if explicit:
        tuner.downstream_task_type = "ener"
    config = MFTConfigManager(tuner).build()
    assert config == _LEGACY_ENER_EXPECTED
    assert json.dumps(config) == json.dumps(_LEGACY_ENER_EXPECTED)
