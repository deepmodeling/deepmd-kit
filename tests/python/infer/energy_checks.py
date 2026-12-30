# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import torch


def _assert_energy_outputs(
    output: tuple[np.ndarray, ...], reference: dict[str, torch.Tensor], *, atomic: bool
) -> None:
    keys = ("energy", "force", "virial")
    if atomic:
        keys += ("atom_energy", "atom_virial")
    for key, actual in zip(keys, output, strict=True):
        np.testing.assert_allclose(
            actual,
            reference[key].detach().cpu().numpy(),
            rtol=1e-10,
            atol=1e-10,
            err_msg=key,
        )
