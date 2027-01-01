# SPDX-License-Identifier: LGPL-3.0-or-later

from copy import (
    deepcopy,
)

from tests.cases.data.paths import (
    WATER_TRAIN,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.training.config import (
    _make_config,
)

_descriptor_se_e2_a = se_a_water_model()["descriptor"]


def _make_multitask_config(
    descriptor: dict,
    data_dir: str = WATER_TRAIN,
    numb_steps: int = 1,
    share_fitting: bool = False,
) -> dict:
    """Build a multi-task config with the given descriptor."""
    config = _make_config(
        data_dir, data_dir, numb_steps=numb_steps, model=se_a_water_model()
    )
    training = config["training"]
    model = config.pop("model")
    shared = {
        "my_type_map": model["type_map"],
        "my_descriptor": deepcopy(descriptor),
    }
    model.update(type_map="my_type_map", descriptor="my_descriptor")
    if share_fitting:
        shared["my_fitting"] = {**model["fitting_net"], "dim_case_embd": 2}
        model["fitting_net"] = "my_fitting"

    tasks = ("model_1", "model_2")
    config["model"] = {
        "shared_dict": shared,
        "model_dict": {key: deepcopy(model) for key in tasks},
    }
    loss = config.pop("loss")
    config["loss_dict"] = {key: deepcopy(loss) for key in tasks}
    data = {key: training.pop(key) for key in ("training_data", "validation_data")}
    training["data_dict"] = {
        key: {**deepcopy(data), "stat_file": f"./stat_files/{key}"} for key in tasks
    }
    training["model_prob"] = dict.fromkeys(tasks, 1.0 / len(tasks))
    training["disp_freq"] = 1
    return config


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
