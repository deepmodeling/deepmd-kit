# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source checkpoints for inference and transfer tests."""

import copy
from pathlib import (
    Path,
)

import torch

from deepmd import (
    checkpoint,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from tests.cases.model_inputs.parameters import (
    resample_zero_parameters,
)


def _save_pt_checkpoint(
    model: torch.nn.Module | dict[str, torch.nn.Module],
    model_params: dict,
    path: str | Path,
) -> None:
    """Save a model and its definition without the state needed for full restart."""
    wrapper = TaskModels(model, model_params=model_params)
    checkpoint.write(path, wrapper)


def _write_checkpoint(path: Path, config: dict, head: str | None = None) -> Path:
    """Save a water model with active residual projections and an optional named head."""
    model = build(copy.deepcopy(config)).to("cpu").eval()
    resample_zero_parameters(model, seed=17, scale=0.05)
    if head is None:
        _save_pt_checkpoint(model, config, path)
    else:
        _save_pt_checkpoint({head: model}, {"model_dict": {head: config}}, path)
    return path
