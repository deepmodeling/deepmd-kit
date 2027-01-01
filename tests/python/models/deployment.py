# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check named deployment results against a direct energy model call."""

import torch

from deepmd.quantities import (
    ModelOutputs,
)

ENERGY_OUTPUTS = ("energy", "atom_energy", "force", "virial", "atom_virial")


def assert_energy_response(
    result: ModelOutputs, expected: dict[str, torch.Tensor]
) -> None:
    """Compare loaded quantities in physical frame, site and Cartesian order."""
    values = {
        "energy": expected["energy"].squeeze(-1),
        "atom_energy": expected["atom_energy"].squeeze(-1),
        "force": expected["force"],
        "virial": expected["virial"].unflatten(-1, (3, 3)),
    }
    if "atom_virial" in expected:
        values["atom_virial"] = expected["atom_virial"].unflatten(-1, (3, 3))
    if "force_mag" in expected:
        values["force_mag"] = expected["force_mag"]
        torch.testing.assert_close(
            result.valid("force_mag"), expected["mask_mag"].squeeze(-1)
        )
    torch.testing.assert_close(result.valid("atom_energy"), expected["mask"].bool())
    torch.testing.assert_close(dict(result), values, rtol=1e-10, atol=1e-10)
