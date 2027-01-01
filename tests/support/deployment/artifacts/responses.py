# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare named energy responses in physical frame, site and Cartesian order."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from deepmd.atomistic.quantities import (
        ModelOutputs,
    )


ENERGY_OUTPUTS = ("energy", "force", "virial", "atom_energy", "atom_virial")


def energy_value(expected: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """Read one direct model tensor on its physical output axes."""
    value = expected[name]
    if name in ("energy", "atom_energy"):
        assert value.shape[-1] == 1
        return value.squeeze(-1)
    if name in ("virial", "atom_virial"):
        return value.unflatten(-1, (3, 3))
    return value


def assert_energy_response(
    result: ModelOutputs,
    expected: dict[str, torch.Tensor],
    outputs: tuple[str, ...] = ENERGY_OUTPUTS,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> None:
    """Compare the requested quantities and validity masks with a direct model call."""
    assert set(result) == set(outputs)
    for name in outputs:
        value = energy_value(expected, name)
        if name == "force_mag":
            torch.testing.assert_close(
                result.valid(name), expected["mask_mag"].squeeze(-1)
            )
        if name == "atom_energy":
            torch.testing.assert_close(result.valid(name), expected["mask"].bool())
        torch.testing.assert_close(
            result[name],
            value,
            rtol=rtol,
            atol=atol,
            msg=lambda detail, name=name: f"{name}: {detail}",
        )
