# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reproduce molecular masking, dropout and optimizer updates across restart."""

import pickle
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import lmdb
import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    UniMolPretrainModel,
)
from deepmd.integrations.unimol.conversion import (
    convert_unimol_lmdb,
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
from tests.cases.model_inputs.unimol import (
    TYPE_MAP,
)


def _training_input(tmp_path: Path) -> dict:
    rng = np.random.default_rng(0)
    source = tmp_path / "mol.lmdb"
    with lmdb.open(str(source), subdir=False, map_size=1 << 24) as env:
        with env.begin(write=True) as txn:
            for index in range(8):
                molecule = {
                    "atoms": ["C", "N", "O", "H", "C", "H"],
                    "coordinates": [rng.normal(size=(6, 3)).astype(np.float32) * 2.0],
                    "smi": "CNOC",
                }
                txn.put(str(index).encode(), pickle.dumps(molecule))
    data = tmp_path / "converted"
    type_map = list(TYPE_MAP)
    convert_unimol_lmdb(str(source), str(data), type_map=type_map, map_size=1 << 24)
    return {
        "model": {
            "type_map": type_map,
            "descriptor": {
                "type": "unimol",
                "encoder_layers": 1,
                "encoder_embed_dim": 16,
                "encoder_ffn_embed_dim": 32,
                "encoder_attention_heads": 2,
                "max_atoms": 16,
                "virtual_token_position": "origin",
                "seed": 1,
            },
            "fitting_net": {
                "type": "unimol_pretrain",
                "attention_heads": 2,
                "max_atoms": 16,
                "seed": 1,
            },
        },
        "learning_rate": {"type": "exp", "start_lr": 1e-3, "stop_lr": 1e-4},
        "loss": {"type": "unimol", "mask_prob": 0.5},
        "training": {
            "training_data": {"systems": str(data), "batch_size": 2},
            "validation_data": {"systems": str(data), "batch_size": 2},
            "numb_steps": 4,
            "seed": 1,
            "disp_freq": 10,
            "save_freq": 2,
            "enable_ema": True,
            "disp_file": str(tmp_path / "lcurve.out"),
            "save_ckpt": str(tmp_path / "model.ckpt"),
        },
    }


def _run(trainer: Trainer) -> tuple[dict, dict, dict]:
    """Observe consumed labels and the optimizer just after update three."""
    first: dict = {}
    validation: dict = {}
    resumed: dict = {}
    updates = {1: first, 3: resumed}
    step = trainer.start_step

    def record_batch(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        nonlocal step
        if module.training:
            step += 1
            batch = updates.get(step)
        else:
            batch = validation if not validation else None
        if batch is not None:
            for key in ("unimol_token_target", "unimol_coord_target"):
                batch[key] = kwargs["label"][key].detach().clone()

    def record_update(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        if step == 3:
            resumed["optimizer"] = deepcopy(optimizer.state_dict())

    with (
        trainer.wrapper.register_forward_pre_hook(record_batch, with_kwargs=True),
        trainer.optimizer.register_step_post_hook(record_update),
    ):
        trainer.run()
    assert resumed["optimizer"]["state"]
    assert torch.count_nonzero(resumed["unimol_token_target"])
    return first, validation, resumed


@pytest.mark.usefixtures("deterministic_reductions")
def test_restart_reproduces_masking_and_dropout(tmp_path: Path) -> None:
    """Display frequency must not change the next training mask or optimizer state."""
    config = _training_input(tmp_path)
    trainer = Trainer(*resolve_training(deepcopy(config)))
    original = trainer.tasks["Default"].model
    assert isinstance(original, UniMolPretrainModel)
    train, valid, expected_step = _run(trainer)
    torch.testing.assert_close(
        train["unimol_coord_target"], valid["unimol_coord_target"], rtol=0, atol=0
    )
    assert not torch.equal(train["unimol_token_target"], valid["unimol_token_target"])

    config["training"].update(disp_freq=1, save_dir=str(tmp_path / "replay"))
    source = TrainingSource.load(restart_model=str(tmp_path / "model.ckpt-2.pt"))
    resumed = Trainer(*resolve_training(config, source))
    assert resumed.start_step == 2
    _, _, actual_step = _run(resumed)
    torch.testing.assert_close(expected_step, actual_step, rtol=0, atol=0)
    restored = resumed.tasks["Default"].model
    for expected, actual in zip(
        original.parameters(), restored.parameters(), strict=True
    ):
        torch.testing.assert_close(expected.grad, actual.grad)
        torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(
        trainer.model_ema.state_dict(), resumed.model_ema.state_dict()
    )
