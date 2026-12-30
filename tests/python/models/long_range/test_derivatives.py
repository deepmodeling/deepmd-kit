# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial derivatives at contact and finite differences of complete model energies."""

import copy

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.interactions.kernel import (
    LESKernel,
    SOGKernel,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.long_range import (
    KERNELS,
    _config,
    _periodic_model,
)
from ...support.long_range import (
    _message_sensitive,
    _model,
    _tensor,
)
from .reference import (
    _periodic_case,
)


def _assert_energy_derivatives(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None = None,
    *,
    force_atol: float,
    virial_atol: float | None = None,
    hessian_atol: float | None = None,
) -> None:
    """Batch the two signs of every Cartesian or strain perturbation."""
    types = _tensor(atype, torch.int64)
    cell = None if box is None else _tensor(box)
    out = model(_tensor(coord), types, box=cell)

    def negative_slope(samples: torch.Tensor, step: float) -> np.ndarray:
        minus, plus = samples.detach().chunk(2)
        return ((minus - plus) / (2 * step)).cpu().numpy()

    def displace(step: float) -> dict[str, torch.Tensor]:
        delta = np.eye(coord.size).reshape(coord.size, -1, 3) * step
        positions = np.concatenate((coord - delta, coord + delta))
        cells = None if cell is None else cell.repeat(len(positions), 1, 1)
        return model(_tensor(positions), types.repeat(len(positions), 1), box=cells)

    step = 1e-5
    displaced = displace(step)
    force_fd = negative_slope(displaced["energy"], step).reshape(coord.shape)
    assert np.isfinite(force_fd).all() and np.any(force_fd)
    np.testing.assert_allclose(
        out["force"].detach().cpu().numpy(), force_fd, atol=force_atol
    )

    if virial_atol is not None:
        # Positions and cell vectors transform together at fixed fractional
        # coordinates. The first virial index is the displaced component.
        delta = np.eye(9).reshape(9, 3, 3) * step
        strain = np.concatenate((np.eye(3) - delta, np.eye(3) + delta))
        transform = strain.transpose(0, 2, 1)
        samples = model(
            _tensor(coord @ transform),
            types.repeat(len(strain), 1),
            box=None if box is None else _tensor(box @ transform),
        )
        virial_fd = negative_slope(samples["energy"], step)
        np.testing.assert_allclose(
            out["virial"].detach().cpu().numpy().reshape(3, 3),
            virial_fd.reshape(3, 3),
            atol=virial_atol,
        )

    if hessian_atol is not None:
        hessian_model = copy.deepcopy(model)
        hessian_model.enable_hessian()
        hessian = hessian_model(_tensor(coord), types, box=cell)["hessian"]
        hessian = hessian.detach().cpu().numpy().reshape(coord.size, coord.size)
        if box is None:
            step = 5e-6
            displaced = displace(step)
        hessian_fd = negative_slope(displaced["force"], step)
        hessian_fd = hessian_fd.reshape(coord.size, coord.size).T
        np.testing.assert_allclose(hessian, hessian_fd, atol=hessian_atol)
        np.testing.assert_allclose(hessian, hessian.T, atol=1e-10)


def test_bridged_force_matches_finite_differences() -> None:
    """The composition differentiates the complete energy once through the shared graph."""
    config = _config("les", constraint=None)
    # The clamp freezes the separation the descriptor reads below its inner
    # fraction, which would put a kink into the energy along a finite step.
    config.update(type_map=["O", "H"], bridging_method="ZBL", bridging_clamp=None)
    model = get_model(config).to(env.DEVICE).eval()
    rng = np.random.default_rng(5)
    coord = rng.uniform(0.4, 2.2, (1, 4, 3))
    atype = np.array([[0, 1, 0, 1]])
    _assert_energy_derivatives(model, coord, atype, force_atol=1e-8)


@pytest.mark.parametrize(("kernel", "descriptor"), [("les", "dpa4"), ("sog", "dpa4c")])
def test_force_virial_hessian_match_finite_differences(
    kernel: str, descriptor: str
) -> None:
    """Force, affine-strain virial and Hessian are derivatives of the complete energy."""
    model = _model(kernel, descriptor=descriptor)
    # Atoms within the cutoff of each other make the charges depend on the
    # geometry, so the derivatives hold the response of the charges.
    rng = np.random.default_rng(3)
    coord = rng.uniform(0.0, 2.5, (1, 4, 3))
    atype = np.array([[0, 1, 0, 1]])
    if descriptor == "dpa4":
        # Zero-initialized residuals would make the descriptor edge independent.
        model = _message_sensitive(model)
        displaced = coord.copy()
        displaced[0, 0, 0] += 0.07
        types = _tensor(atype, torch.int64)
        energy = model(_tensor(coord), types)["energy"]
        shift = model(_tensor(displaced), types)["energy"] - energy
        assert shift.abs().item() > 1e-4
    _assert_energy_derivatives(
        model, coord, atype, force_atol=1e-8, virial_atol=1e-8, hessian_atol=1e-6
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_les_kernel_derivatives_down_to_contact(dtype: torch.dtype) -> None:
    """The radial derivatives of LES keep the precision of the dtype near contact.

    The derivatives of erf(alpha r) / r subtract terms that agree to second
    order in alpha r, which the series of the kernel avoids; the reference
    differentiates in 40-digit arithmetic.
    """
    import mpmath

    alpha = 0.8
    kernel = LESKernel(alpha=alpha)
    r = torch.tensor(
        np.geomspace(1e-5, 6.0, 80), dtype=dtype, device=env.DEVICE
    ).requires_grad_(True)
    (first,) = torch.autograd.grad(kernel(r * r).sum(), r, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), r)

    def les(t: mpmath.mpf) -> mpmath.mpf:
        return mpmath.erf(alpha * t) / t

    rtol = 2e-5 if dtype == torch.float32 else 1e-11
    for order, actual in ((1, first), (2, second)):
        with mpmath.workdps(40):
            expected = np.array(
                [
                    float(mpmath.diff(les, mpmath.mpf(float(t)), order))
                    for t in r.detach().cpu()
                ]
            )
        # The second derivative changes sign near 1.2 Å, where it is the
        # difference of terms much larger than itself.
        np.testing.assert_allclose(
            actual.detach().cpu().numpy(),
            expected,
            rtol=rtol,
            atol=rtol * np.abs(expected).max(),
            err_msg=str(order),
        )

    # The curvature and its derivatives involve higher-order cancellation
    # than the scalar interaction. Check both sides of each series boundary.
    t = _tensor(np.array([0.0624, 0.0625, 0.066, 0.999, 1.0, 1.001]), dtype)
    r_sq = (t / alpha**2).requires_grad_()
    _, _, curvature = kernel.evaluate_multipole(r_sq, kernel.coefficients(r_sq))

    def radial(s: mpmath.mpf) -> mpmath.mpf:
        return les(mpmath.sqrt(s))

    with mpmath.workdps(40):
        for order in (2, 3, 4):
            if order > 2:
                (curvature,) = torch.autograd.grad(
                    curvature.sum(), r_sq, create_graph=True
                )
            expected = np.array(
                [
                    float(4 * mpmath.diff(radial, mpmath.mpf(float(s)), order))
                    for s in r_sq.detach().cpu()
                ]
            )
            np.testing.assert_allclose(
                curvature.detach().cpu().numpy(), expected, rtol=rtol, atol=rtol
            )


@pytest.mark.parametrize("kernel", ["les", "sog"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_radial_coefficients_at_contact(kernel: str, dtype: torch.dtype) -> None:
    """The Cartesian gradient and Hessian coefficients stay finite at contact."""
    options = KERNELS[kernel].copy()
    cls = LESKernel if options.pop("type") == "les" else SOGKernel
    interaction = cls(**options).to(env.DEVICE)
    radii = np.r_[0.0, np.geomspace(1e-5, 6.0, 80)]
    r_sq = _tensor(radii**2, dtype).requires_grad_()
    k, a, c = interaction.evaluate_multipole(r_sq, interaction.coefficients(r_sq))
    # Differentiating the scalar closed form twice in float32 loses
    # precision near the boundary of its shorter series.
    reference_sq = r_sq.detach().double().requires_grad_()
    expected = interaction(reference_sq)
    da = 2 * torch.autograd.grad(expected.sum(), reference_sq, create_graph=True)[0]
    dc = 2 * torch.autograd.grad(da.sum(), reference_sq)[0]
    rtol = 2e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(k, expected.to(dtype))
    torch.testing.assert_close(a, da.to(dtype), rtol=rtol, atol=rtol)
    torch.testing.assert_close(c, dc.to(dtype), rtol=rtol, atol=rtol)
    assert torch.isfinite(torch.autograd.grad(c.sum(), r_sq)[0]).all()


@pytest.mark.parametrize(
    ("kernel", "mode", "force_atol", "virial_atol", "hessian_atol"),
    [
        ("les", "ragged", 1e-6, 1e-5, 1e-4),
        ("sog", "pme", 1e-5, 1e-4, None),
    ],
)
def test_periodic_energy_derivatives(
    kernel: str,
    mode: str,
    force_atol: float,
    virial_atol: float,
    hessian_atol: float | None,
) -> None:
    """The reciprocal response includes the charges and the strained cell."""
    _assert_energy_derivatives(
        _periodic_model(kernel, mode),
        *_periodic_case(),
        force_atol=force_atol,
        virial_atol=virial_atol,
        hessian_atol=hessian_atol,
    )
