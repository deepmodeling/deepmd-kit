# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
)
from tests.cases.model_inputs.dpa4c import _config as dpa4c_config

KERNELS = {
    "les": {"type": "les", "alpha": 0.8},
    "sog": {"type": "sog", "amplitude": [0.7, -0.2, 0.1], "width": [0.8, 1.7, 3.2]},
}


CHANNELS = {"les": 1, "sog": 3}


NEUTRAL = {"source": "neutral"}


def long_range_config(kernel: str, constraint: dict | None = NEUTRAL) -> dict:
    """Build an independent latent-charge definition for the selected kernel."""
    return {
        "type": "latent_charge",
        "channels": CHANNELS[kernel],
        "charge_net": {"neuron": [8, 8], "precision": "float64", "seed": 23},
        "kernel": copy.deepcopy(KERNELS[kernel]),
        "charge_constraint": copy.deepcopy(constraint),
    }


def _config(
    kernel: str = "les",
    constraint: dict | None = NEUTRAL,
    descriptor: str = "dpa4c",
) -> dict:
    """Build a small float64 model with a long-range module."""
    config = {"dpa4": dpa4_model_config, "dpa4c": dpa4c_config}[descriptor]()
    if descriptor == "dpa4c":
        config["descriptor"].update(channels=8, lmax=2)
    config["type_map"] = ["A", "B"]
    config["long_range"] = long_range_config(kernel, constraint)
    return config


def _model(kernel: str = "les", **kwargs: object) -> torch.nn.Module:
    return build(_config(kernel, **kwargs)).to(default_device()).eval()


def _periodic_model(
    kernel: str,
    mode: str = "ragged",
    *,
    boxes: np.ndarray | None = None,
    descriptor: str = "dpa4c",
    constraint: dict | None = NEUTRAL,
    **options: object,
) -> torch.nn.Module:
    """Build the periodic model and size a fixed grid from the supplied cells."""
    config = _config(kernel, constraint=constraint, descriptor=descriptor)
    config["long_range"].update(periodic=True, k_grid_mode=mode, **options)
    model = build(config).to(default_device()).eval()
    if mode == "fixed" and boxes is not None:
        cells = torch.as_tensor(boxes, dtype=torch.float64).reshape(-1, 9)
        model.atomic_model.long_range.compute_input_stats([{"box": cells}])
    return model


def _tensor(x: np.ndarray, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.tensor(x, dtype=dtype, device=default_device())


def _batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Three frames of 6, 3 and 5 real atoms, padded to a common width."""
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, 6.0, (3, 6, 3))
    atype = np.array(
        [[0, 1, 0, 1, 1, 0], [1, 0, 0, -1, -1, -1], [0, 0, 1, 1, 0, -1]],
        dtype=np.int64,
    )
    return _tensor(coord), _tensor(atype, torch.int64)


def _set_constant_charges(atomic: torch.nn.Module, charges: np.ndarray) -> None:
    """Isolate the pair energy with a charge vector for each atom type."""
    with torch.no_grad():
        for name, parameter in atomic.named_parameters():
            if ".kernel." not in f".{name}":
                parameter.zero_()
        bias = atomic.long_range.charge_net.bias_atom_e
        assert bias.shape == charges.shape
        bias.copy_(bias.new_tensor(charges))


def _mesh_boundary_model() -> torch.nn.Module:
    """Isolate the PME energy jump as one lattice length exceeds 9 Å."""
    config = _config()
    config["type_map"] = ["O", "H"]
    config["long_range"].update(
        periodic=True, k_grid_mode="pme", pme_spacing=4.5, pme_order=2
    )
    model = build(config).cpu().eval()
    _set_constant_charges(model.atomic_model, np.array([[1.0], [-1.0]]))
    return model


def _vacuum_model() -> torch.nn.Module:
    config = _config("les", constraint={"source": "charge_spin"})
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    config["fitting_net"]["vacuum_ref"] = True
    return build(config).to(default_device()).eval()


def _compressible_config(
    kernel: str,
    constraint: dict | None = NEUTRAL,
    *,
    width: int = 32,
    charge: tuple[int, ...] = (16, 16),
) -> dict:
    """A float32 descriptor and two networks of known hidden widths."""
    config = _compressed_config()
    config["fitting_net"]["neuron"] = [width, width]
    config["long_range"] = long_range_config(kernel, constraint=constraint)
    config["long_range"]["charge_net"] = {"neuron": list(charge), "seed": 23}
    return config


def _fused_config(
    kernel: str,
    periodic: bool,
    *,
    width: int = 32,
    charge: tuple[int, ...] = (16, 16),
    dual_block: bool = False,
) -> dict:
    """A scalar charge projection eligible for the fused operator."""
    config = _compressible_config(
        kernel, NEUTRAL if kernel == "les" else None, width=width, charge=charge
    )
    config["long_range"].update(channels=1, periodic=periodic)
    if kernel == "sog":
        config["long_range"]["kernel"] = {"type": "sog", "n_gaussian": 4}
    if dual_block:
        config["descriptor"].update(channels=32, n_blocks=2, rcut=[3.0, 2.5])
    return config


def _perturbed_model(config: dict) -> torch.nn.Module:
    """Build the model of ``config`` with every parameter moved off its initial value."""
    model = build(config).to(default_device()).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    return model
