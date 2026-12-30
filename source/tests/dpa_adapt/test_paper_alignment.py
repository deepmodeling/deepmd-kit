# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the serialized MFT property and energy configurations."""

from __future__ import (
    annotations,
)

import json

from dpa_adapt.config.manager import (
    MFTConfigManager,
)
from dpa_adapt.mft import (
    MFTFineTuner,
)
from dpa_adapt.trainer import (
    DPA3_DESCRIPTOR_DEFAULT,
)


def _tuner(task: str) -> MFTFineTuner:
    tuner = MFTFineTuner(
        "model.pt",
        aux_branch="SPICE2",
        type_map=["H", "C", "N", "O"],
        fitting_net_params={
            "type": "ener",
            "neuron": [240, 240, 240],
            "dim_case_embd": 31,
            "seed": 1,
        },
        downstream_task_type=task,
        property_name="homo",
    )
    tuner.train_data = ["qm9"]
    tuner.aux_data = ["spice2"]
    return tuner


def test_mft_property_config() -> None:
    """Check the QM9 property branch and the pretrained auxiliary head."""
    tuner = _tuner("property")
    params = {"type_map": tuner.type_map, "descriptor": DPA3_DESCRIPTOR_DEFAULT}
    config = json.loads(json.dumps(MFTConfigManager(tuner).build(params)))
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

    descriptor = config["model"]["shared_dict"]["shared_descriptor"]
    assert descriptor["activation_function"] == "silut:3.0"
    assert descriptor["repflow"]["fix_stat_std"] == 0.3
    assert config["learning_rate"]["decay_steps"] == 1000
    assert config["training"]["gradient_max_norm"] == 5.0

    data = config["training"]["data_dict"]
    assert data["SPICE2"]["training_data"]["batch_size"] == "auto:128"
    assert data["property"]["training_data"]["batch_size"] == "auto:512"
    assert config["training"]["model_prob"] == {"SPICE2": 0.5, "property": 0.5}


def test_mft_energy_config() -> None:
    """Both energy tasks inherit the source fitting net and share its descriptor."""
    tuner = _tuner("ener")
    params = {"type_map": tuner.type_map, "descriptor": DPA3_DESCRIPTOR_DEFAULT}
    config = MFTConfigManager(tuner).build(params)
    models = config["model"]["model_dict"]
    assert set(models) == {"SPICE2", "DOWNSTREAM"}
    for model in models.values():
        assert model["finetune_head"] == "SPICE2"
        assert model["fitting_net"] == tuner.fitting_net_params
        assert model["type_map"] == "type_map"
        assert model["descriptor"] == "shared_descriptor"
    shared = config["model"]["shared_dict"]
    assert shared["shared_descriptor"] == DPA3_DESCRIPTOR_DEFAULT
    assert config["learning_rate"]["decay_steps"] == 5000
    loss = config["loss_dict"]
    assert (
        loss["DOWNSTREAM"]
        == loss["SPICE2"]
        == {
            "type": "ener",
            "start_pref_e": 0.2,
            "limit_pref_e": 20,
            "start_pref_f": 100,
            "limit_pref_f": 60,
            "start_pref_v": 0.02,
            "limit_pref_v": 1,
        }
    )
    training = config["training"]
    assert training["model_prob"] == {"SPICE2": 0.5, "DOWNSTREAM": 1.0}
    for group in training["data_dict"].values():
        assert group["training_data"]["batch_size"] == tuner.batch_size
