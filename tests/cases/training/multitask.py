# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np

from ..data.columns import (
    write_system,
)
from ..paths import (
    WATER_TRAIN,
)
from .config import (
    _make_config,
    se_a_water_model,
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


def _generate_random_data_dir(
    path: str,
    atom_types: list[int],
    nframes: int,
    seed: int,
    nfparam: int = 0,
    naparam: int = 0,
) -> None:
    """Create a minimal deepmd data directory with random data."""
    rng = np.random.RandomState(seed)
    natoms = len(atom_types)
    # The cell is just wider than twice the 3 Å descriptor cutoff.
    box_length = 6.5
    fields = {
        "box": np.tile((np.eye(3) * box_length).flatten(), (nframes, 1)),
        "coord": rng.random((nframes, natoms * 3)) * box_length,
        "energy": rng.random(nframes),
        "force": rng.random((nframes, natoms * 3)),
    }
    if nfparam > 0:
        fields["fparam"] = rng.random((nframes, nfparam))
    if naparam > 0:
        fields["aparam"] = rng.random((nframes, natoms * naparam))
    write_system(Path(path), np.asarray(atom_types), [fields])
