# SPDX-License-Identifier: LGPL-3.0-or-later
"""Models with active inter-block messages across analytical bridges."""

from copy import (
    deepcopy,
)

import torch

from deepmd.execution.bindings.factory import (
    get_model,
)

from ...cases.models.bridging import (
    ZBL_CONFIG,
)
from .torch_module import (
    message_sensitive_descriptor,
)


def perturb_weights(model: torch.nn.Module, *, seed: int = 11) -> None:
    """Move the weights off their initialization so outputs depend on geometry."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point():
                noise = torch.randn(
                    parameter.shape,
                    generator=generator,
                    dtype=parameter.dtype,
                    device="cpu",
                )
                parameter.add_(0.3 * noise.to(parameter.device))


def _bridged_model(spin: bool = False) -> torch.nn.Module:
    """Activate zero-initialized residuals so stale ghost features affect energy."""
    config = deepcopy(ZBL_CONFIG)
    if spin:
        config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    model = get_model(config)
    learned = model.atomic_model.models[0]
    learned.descriptor = message_sensitive_descriptor(learned.descriptor)
    return model.to(torch.float64).cpu().eval()


def _dpa4c_model(*, bridged: bool, blocks: int) -> torch.nn.Module:
    config = {
        "type_map": ["O", "He"] if bridged else ["O", "H"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": [4.0] + [3.5] * (blocks - 1),
            "n_blocks": blocks,
            "channels": 16,
            "lmax": 3,
            "n_radial": 8,
            "radial_modes": 2,
            "precision": "float64",
            "seed": 7,
        },
        "fitting_net": {"neuron": [16, 16], "precision": "float64", "seed": 7},
    }
    if bridged:
        config.update(bridging_method="zbl", bridging_clamp=0.75)
    model = get_model(config).cpu().eval()
    perturb_weights(model)
    return model
