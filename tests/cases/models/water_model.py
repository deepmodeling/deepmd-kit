# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)

import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.runtime import (
    env,
)

from ..data.exchange import (
    _DPA3_CONFIG,
)
from .bounded_descriptors import (
    DPA1_CONFIG,
    DPA2_CONFIG,
)
from .dpa4 import (
    dpa4_model_config,
)
from .dpa4c import _config as dpa4c_config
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
                "dpa1": DPA1_CONFIG,
                "dpa2": DPA2_CONFIG,
                "dpa3": _DPA3_CONFIG,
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


def _write_checkpoint(
    path: Path,
    kind: str,
    head: str | None = None,
    *,
    config: dict | None = None,
) -> Path:
    params = _config(kind) if config is None else copy.deepcopy(config)
    model = get_model(copy.deepcopy(params)).to("cpu").eval()
    generator = torch.Generator(device="cpu").manual_seed(17)
    with torch.no_grad():
        for parameter in model.parameters():
            if torch.count_nonzero(parameter) == 0:
                parameter.copy_(
                    0.05
                    * torch.randn(
                        parameter.shape,
                        generator=generator,
                        dtype=parameter.dtype,
                        device="cpu",
                    )
                )
    wrapper = ModelState(
        model if head is None else {head: model},
        model_params=params if head is None else {"model_dict": {head: params}},
    )
    torch.save({"model": wrapper.state_dict()}, path)
    return path
