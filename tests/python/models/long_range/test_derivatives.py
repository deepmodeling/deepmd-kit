# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial derivatives at contact and finite differences of complete model energies."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.long_range import (
    LESKernel,
    SOGKernel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.long_range import (
    KERNELS,
    _config,
    _model,
    _periodic_model,
    _tensor,
)
from tests.cases.data.periodic import (
    _periodic_case,
)
from tests.cases.model_inputs.dpa4 import (
    message_sensitive_descriptor,
)
from tests.python.models.long_range.derivatives import (
    _assert_energy_derivatives,
)


def test_bridged_force_matches_finite_differences() -> None:
    """The composition differentiates the complete energy once through the shared graph."""
    config = _config("les", constraint=None)
    # Disable the clamp to isolate the derivatives of the summed energy.
    config.update(type_map=["O", "H"], bridging_method="ZBL", bridging_clamp=None)
    model = build(config).to(default_device()).eval()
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
        atomic = model.atomic_model
        atomic.descriptor = message_sensitive_descriptor(atomic.descriptor)
        displaced = coord.copy()
        displaced[0, 0, 0] += 0.07
        types = _tensor(atype, torch.int64)
        energy = forward_graph(model, _tensor(coord), types)["energy"]
        shift = forward_graph(model, _tensor(displaced), types)["energy"] - energy
        assert shift.abs().item() > 1e-4
    _assert_energy_derivatives(
        model,
        coord,
        atype,
        force_atol=1e-8,
        virial_atol=1e-8,
        hessian_atol=1e-6,
        hessian_step=5e-6,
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
        np.geomspace(1e-5, 6.0, 80), dtype=dtype, device=default_device()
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
    interaction = cls(**options).to(default_device())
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
