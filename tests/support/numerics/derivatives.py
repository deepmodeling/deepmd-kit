# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)

import numpy as np
import torch


def _finite_difference(
    energy: Callable[[np.ndarray], np.ndarray], x: np.ndarray, delta: float
) -> np.ndarray:
    """Batch all positive and negative displacements of a single frame."""
    step = np.eye(x.size, dtype=x.dtype).reshape(-1, *x.shape[1:]) * delta
    plus, minus = np.split(energy(np.concatenate((x + step, x - step))), 2)
    return ((plus - minus) / (2.0 * delta)).reshape(x.shape)


def assert_derivative(
    key: str,
    actual: np.ndarray,
    reference: np.ndarray,
    *,
    atol: float,
    rtol: float = 0.0,
) -> None:
    """Require a finite difference that distinguishes a disconnected derivative."""
    assert np.isfinite(actual).all() and np.isfinite(reference).all(), key
    signal = np.abs(reference).max()
    assert signal > atol + rtol * signal, key
    np.testing.assert_allclose(actual, reference, rtol=rtol, atol=atol, err_msg=key)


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


def check_inversion(
    original: dict[str, torch.Tensor],
    inverted: dict[str, torch.Tensor],
    energy_tol: float = 2e-9,
) -> None:
    """Spatial inversion reverses forces and preserves energies and virials."""
    assert original["force"].abs().max() > 1e-8
    for key, sign, tol in (
        ("energy", 1, energy_tol),
        ("force", -1, 2e-9),
        ("virial", 1, 2e-9),
    ):
        assert torch.isfinite(original[key]).all(), key
        torch.testing.assert_close(
            inverted[key], sign * original[key], atol=tol, rtol=tol
        )
