# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small charge models and prediction checks for open and periodic systems."""

import numpy as np
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.models.dpa4 import (
    jitter_zero_arrays,
)
from ...cases.models.dpa4c import (
    _compressed_config,
)
from ...cases.models.long_range import (
    NEUTRAL,
    _config,
)

OUTPUT_NAMES = ("energy", "force", "virial", "atom_energy", "atom_virial")


def _model(kernel: str = "les", **kwargs: object) -> torch.nn.Module:
    return get_model(_config(kernel, **kwargs)).to(env.DEVICE).eval()


def _message_sensitive(model: torch.nn.Module, seed: int = 99) -> torch.nn.Module:
    """Replace the DPA4 descriptor of ``model`` with one whose zero-init residuals are jittered.

    DPA4 zero-initializes its residual output projections, which leaves a
    freshly constructed descriptor independent of its neighbor edges; a
    derivative check of the learned energy that route would then be vacuous.
    Jittering every exactly-zero float array of the serialized descriptor
    makes its read-out depend on the geometry, so the charges respond to it.
    The descriptor is replaced in place; the same model object is returned.
    """
    descriptor = model.atomic_model.descriptor
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    model.atomic_model.descriptor = (
        DescrptDPA4.deserialize(data).to(env.DEVICE).train(descriptor.training)
    )
    return model


def _tensor(x: np.ndarray, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.tensor(x, dtype=dtype, device=env.DEVICE)


def _batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Three frames of 6, 3 and 5 real atoms, padded to a common width."""
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, 6.0, (3, 6, 3))
    atype = np.array(
        [[0, 1, 0, 1, 1, 0], [1, 0, 0, -1, -1, -1], [0, 0, 1, 1, 0, -1]],
        dtype=np.int64,
    )
    return _tensor(coord), _tensor(atype, torch.int64)


def _set_constant_charges(atomic: torch.nn.Module, charges: list[float]) -> None:
    """Isolate the pair energy by fixing the first charge channel by type."""
    with torch.no_grad():
        for name, parameter in atomic.named_parameters():
            if ".kernel." not in f".{name}":
                parameter.zero_()
        bias = atomic.long_range.charge_net.bias_atom_e
        bias.zero_()
        bias[:, 0] = bias.new_tensor(charges)


def _vacuum_model() -> torch.nn.Module:
    config = _config("les", constraint={"source": "charge_spin"})
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    config["fitting_net"]["vacuum_ref"] = True
    return get_model(config).to(env.DEVICE).eval()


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
    config["long_range"] = _config(kernel, constraint=constraint)["long_range"]
    config["long_range"]["charge_net"] = {"neuron": list(charge), "seed": 23}
    return config


def _fused_config(
    kernel: str,
    periodic: bool,
    *,
    width: int = 32,
    charge: tuple[int, ...] = (16, 16),
    blocks: int = 1,
) -> dict:
    """A scalar charge projection eligible for the fused operator."""
    config = _compressible_config(
        kernel, NEUTRAL if kernel == "les" else None, width=width, charge=charge
    )
    config["long_range"].update(channels=1, periodic=periodic)
    if kernel == "sog":
        config["long_range"]["kernel"] = {"type": "sog", "n_gaussian": 4}
    if blocks == 2:
        config["descriptor"].update(channels=32, n_blocks=2, rcut=[3.0, 2.5])
    return config


def _perturbed_model(config: dict) -> torch.nn.Module:
    """Build the model of ``config`` with every parameter moved off its initial value."""
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    return model


def _assert_inference_outputs(
    actual: tuple[np.ndarray, ...],
    expected: dict[str, torch.Tensor],
    tol: float = 1e-10,
) -> None:
    for name, value in zip(OUTPUT_NAMES, actual, strict=True):
        np.testing.assert_allclose(
            value,
            expected[name].detach().cpu().numpy(),
            rtol=tol,
            atol=tol,
            err_msg=name,
        )
