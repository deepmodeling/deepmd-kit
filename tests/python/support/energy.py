# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import torch

OUTPUT_NAMES = ("energy", "force", "virial", "atom_energy", "atom_virial")


def _assert_energy_outputs(
    output: tuple[np.ndarray, ...],
    reference: dict[str, torch.Tensor],
    *,
    atomic: bool = True,
    tol: float = 1e-10,
) -> None:
    keys = OUTPUT_NAMES if atomic else OUTPUT_NAMES[:3]
    for key, actual in zip(keys, output, strict=True):
        expected = reference[key].detach().cpu().numpy()
        assert actual.shape == expected.shape, key
        assert np.isfinite(expected).all(), key
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=tol,
            atol=tol,
            err_msg=key,
        )


def _assert_spin_outputs(
    output: tuple[np.ndarray, ...],
    reference: dict[str, torch.Tensor],
    *,
    atomic: bool = True,
    tol: float = 1e-10,
) -> None:
    _assert_energy_outputs(output[:-2], reference, atomic=atomic, tol=tol)
    np.testing.assert_allclose(
        output[-2],
        reference["force_mag"].detach().cpu().numpy(),
        rtol=tol,
        atol=tol,
        equal_nan=False,
    )
    np.testing.assert_array_equal(
        output[-1], reference["mask_mag"].detach().cpu().numpy()
    )
