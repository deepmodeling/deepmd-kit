# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)

from ..training.checkpoints import (
    _save_pt_checkpoint,
)
from .bounded_descriptors import (
    DPA2_CONFIG,
)
from .dpa1 import (
    SMALL_DPA1_CONFIG,
)
from .dpa3 import (
    EXCHANGE_CONFIG,
)
from .dpa4 import (
    dpa4_model_config,
)
from .dpa4c import _config as dpa4c_config
from .parameters import (
    resample_zero_parameters,
)
from .se_e2_a import (
    model_se_e2_a,
)


def _config(kind: str) -> dict:
    if kind == "dpa4":
        config = dpa4_model_config()
        config["descriptor"].update(channels=4, n_radial=3, lmax=1, n_blocks=1)
        config["fitting_net"]["neuron"] = [8]
    elif kind == "dpa4c":
        config = dpa4c_config()
        config["descriptor"].update(channels=8, lmax=2, precision="float32")
        config["fitting_net"]["neuron"] = [8]
        config["fitting_net"]["precision"] = "float32"
    else:
        config = copy.deepcopy(
            {
                "dpa1": SMALL_DPA1_CONFIG,
                "dpa2": DPA2_CONFIG,
                "dpa3": EXCHANGE_CONFIG,
                "se_e2_a": model_se_e2_a,
            }[kind]
        )
    config["type_map"] = ["O", "H"]
    if kind == "se_e2_a":
        config["descriptor"]["sel"] = config["descriptor"]["sel"][:2]
    if env.DEVICE.type == "cuda":
        config["descriptor"]["precision"] = "float32"
        config["fitting_net"]["precision"] = "float32"
        if kind == "dpa4":
            config["descriptor"]["channels"] = 32
    return config


def _write_checkpoint(path: Path, config: dict, head: str | None = None) -> Path:
    """Save a water model with active residual projections and an optional named head."""
    model = get_model(copy.deepcopy(config)).to("cpu").eval()
    resample_zero_parameters(model, seed=17, scale=0.05)
    if head is None:
        _save_pt_checkpoint(model, config, path)
    else:
        _save_pt_checkpoint({head: model}, {"model_dict": {head: config}}, path)
    return path
