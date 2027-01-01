# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare an installed program with the model before deployment transforms."""

from pathlib import (
    Path,
)

import torch

from deepmd import (
    deploy,
    execution,
)
from deepmd.deploy.loader import (
    Evaluator,
)
from deepmd.quantities import (
    ModelOutputs,
)

ENERGY = ("energy", "force", "virial", "atom_energy", "atom_virial")


def freeze_frames(
    source: Path | torch.nn.Module,
    path: Path,
    outputs: tuple[str, ...] = ENERGY,
    *,
    compression: str = "off",
    periodic: str = "source",
) -> Evaluator:
    """Build and reopen only whole-frame entries for the requested quantities."""
    target = execution.Target(torch.device("cpu"))
    request = execution.Request(outputs)
    artifact = deploy.freeze(
        source,
        path,
        entries=((request, target),),
        compression=compression,
        periodic=periodic,
    )
    return deploy.load(path, request=request, target=target, expected=artifact.identity)


def assert_frame_outputs(
    actual: ModelOutputs,
    expected: dict[str, torch.Tensor],
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> None:
    """Compare direct model tensors with named results in their physical axes."""
    for name, value in actual.items():
        torch.testing.assert_close(
            value,
            expected[name].reshape_as(value),
            rtol=rtol,
            atol=atol,
            msg=lambda detail, name=name: f"{name}: {detail}",
        )
