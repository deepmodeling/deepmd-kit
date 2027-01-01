# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small charge models and prediction checks for open and periodic systems."""

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.models.dpa4c import (
    _compressed_config,
)
from ...cases.models.long_range import (
    NEUTRAL,
    _config,
    long_range_config,
)
from .model_checks import (
    assert_derivative,
)


def _model(kernel: str = "les", **kwargs: object) -> torch.nn.Module:
    return build(_config(kernel, **kwargs)).to(env.DEVICE).eval()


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
    model = build(config).to(env.DEVICE).eval()
    if mode == "fixed" and boxes is not None:
        cells = torch.as_tensor(boxes, dtype=torch.float64).reshape(-1, 9)
        model.atomic_model.long_range.compute_input_stats([{"box": cells}])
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


def _set_constant_charges(atomic: torch.nn.Module, charges: np.ndarray) -> None:
    """Isolate the pair energy with a charge vector for each atom type."""
    with torch.no_grad():
        for name, parameter in atomic.named_parameters():
            if ".kernel." not in f".{name}":
                parameter.zero_()
        bias = atomic.long_range.charge_net.bias_atom_e
        assert bias.shape == charges.shape
        bias.copy_(bias.new_tensor(charges))


def _vacuum_model() -> torch.nn.Module:
    config = _config("les", constraint={"source": "charge_spin"})
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    config["fitting_net"]["vacuum_ref"] = True
    return build(config).to(env.DEVICE).eval()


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
    model = build(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    return model


def _interaction_gradients(
    model: torch.nn.Module, outputs: dict[str, torch.Tensor]
) -> dict[str, tuple[torch.Tensor, ...]]:
    """Check energy and force losses separately for every active interaction weight."""
    interaction = model.atomic_model.long_range
    bias = interaction.charge_net.nets[0].layers[-1].b
    params = dict(interaction.named_parameters())
    gradients = {}
    for key in ("energy", "force"):
        gradients[key] = torch.autograd.grad(
            outputs[key].square().sum(),
            tuple(params.values()),
            retain_graph=key == "energy",
        )
        for (name, parameter), grad in zip(params.items(), gradients[key], strict=True):
            assert torch.isfinite(grad).all(), (key, name)
            if parameter is bias and interaction.charge_constraint is not None:
                # The neutral projection removes a common bias on channel zero.
                grad = grad[..., 1:]
            if grad.numel():
                assert grad.abs().max() > 0, (key, name)
    return gradients


def _assert_energy_derivatives(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None = None,
    *,
    force_atol: float,
    step: float = 1e-5,
    hessian_step: float | None = None,
    output: dict[str, torch.Tensor] | None = None,
    virial_atol: float | None = None,
    hessian_atol: float | None = None,
) -> None:
    """Batch the two signs of every Cartesian or strain perturbation."""
    types = _tensor(atype, torch.int64)
    cell = None if box is None else _tensor(box)
    out = (
        forward_graph(model, _tensor(coord), types, box=cell)
        if output is None
        else output
    )

    def negative_slope(samples: torch.Tensor, step: float) -> np.ndarray:
        minus, plus = samples.detach().chunk(2)
        return ((minus - plus) / (2 * step)).cpu().numpy()

    def displace(step: float, *fields: str) -> dict[str, torch.Tensor]:
        delta = np.eye(coord.size).reshape(coord.size, -1, 3) * step
        positions = np.concatenate((coord - delta, coord + delta))
        cells = None if cell is None else cell.repeat(len(positions), 1, 1)
        return forward_graph(
            model,
            _tensor(positions),
            types.repeat(len(positions), 1),
            box=cells,
            request=frozenset(fields),
        )

    shared = hessian_atol is not None and hessian_step in (None, step)
    displaced = (
        displace(step, "energy", "force") if shared else displace(step, "energy")
    )
    force_fd = negative_slope(displaced["energy"], step).reshape(coord.shape)
    assert_derivative(
        "force",
        out["force"].detach().cpu().numpy(),
        force_fd,
        atol=force_atol,
        rtol=1e-7,
    )

    if virial_atol is not None:
        # Positions and cell vectors transform together at fixed fractional
        # coordinates. The first virial index is the displaced component.
        delta = np.eye(9).reshape(9, 3, 3) * step
        strain = np.concatenate((np.eye(3) - delta, np.eye(3) + delta))
        transform = strain.transpose(0, 2, 1)
        samples = forward_graph(
            model,
            _tensor(coord @ transform),
            types.repeat(len(strain), 1),
            box=None if box is None else _tensor(box @ transform),
            request=frozenset({"energy"}),
        )
        virial_fd = negative_slope(samples["energy"], step)
        assert_derivative(
            "virial",
            out["virial"].detach().cpu().numpy().reshape(3, 3),
            virial_fd.reshape(3, 3),
            atol=virial_atol,
            rtol=1e-7,
        )

    if hessian_atol is not None:
        hessian = forward_graph(
            model, _tensor(coord), types, box=cell, compute_hessian=True
        )["hessian"]
        hessian = hessian.detach().cpu().numpy().reshape(coord.size, coord.size)
        if hessian_step is not None and hessian_step != step:
            step = hessian_step
            displaced = displace(step, "force")
        hessian_fd = negative_slope(displaced["force"], step)
        hessian_fd = hessian_fd.reshape(coord.size, coord.size).T
        assert_derivative("hessian", hessian, hessian_fd, atol=hessian_atol, rtol=1e-7)
        np.testing.assert_allclose(hessian, hessian.T, atol=1e-10)
