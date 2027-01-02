# SPDX-License-Identifier: LGPL-3.0-or-later
"""Two-rank training inputs, model state and chief-only output checks."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.sources.npy import (
    _create_small_system,
)
from tests.cases.training.config import (
    _make_config,
)


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """Seven training frames expose rounding at the end of a two-rank epoch."""
    root = tmp_path_factory.mktemp("ddp_data")
    training, validation = str(root / "train"), str(root / "validation")
    _create_small_system(training, nframes=7)
    _create_small_system(validation, nframes=2)
    for path, frames in ((training, 7), (validation, 2)):
        np.save(Path(path) / "set.000" / "dipole.npy", np.ones((frames, 3)))
    return training, validation


def _trainer(
    config: dict, source: TrainingSource | None = None, branch: str | None = None
) -> Trainer:
    trainer = Trainer(*resolve_training(config, source, source_task=branch))
    assert next(trainer.wrapper.parameters()).device == default_device()
    return trainer


def _training_weights(rank: int, trainer: Trainer) -> dict[str, torch.Tensor]:
    """Only the chief writes the learning curve and checkpoints."""
    assert Path("lcurve.out").is_file() == (rank == 0)
    assert any(Path.cwd().glob("*.pt")) == (rank == 0)
    return {name: p.detach().cpu() for name, p in trainer.wrapper.named_parameters()}


def _state(trainer: Trainer) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in trainer.wrapper.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


@pytest.fixture(scope="module")
def pretrained(
    data: tuple[str, str], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Share one immutable single-process checkpoint and its in-memory reference."""
    root = tmp_path_factory.mktemp("pretrained")
    with pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(root)
        trainer = _trainer(_make_config(*data, numb_steps=2))
        trainer.run()
        return root / "model.ckpt-2.pt", _state(trainer)


def _weights(trainer: Trainer) -> dict[str, torch.Tensor]:
    """Retain independent copies of the current parameters on each rank."""
    return {
        name: value.detach().clone()
        for name, value in trainer.wrapper.named_parameters()
    }


def _gradients(trainer: Trainer) -> dict[str, torch.Tensor]:
    """Copy each available gradient before the next optimizer update."""
    return {
        name: p.grad.detach().cpu().clone()
        for name, p in trainer.wrapper.named_parameters()
        if p.grad is not None
    }
