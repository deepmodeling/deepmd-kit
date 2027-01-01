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
from tests.support.deployment.artifacts.responses import ENERGY_OUTPUTS as ENERGY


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
