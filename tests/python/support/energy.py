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
