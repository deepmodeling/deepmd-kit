# SPDX-License-Identifier: LGPL-3.0-or-later
"""Serialize PyTorch Exportable checkpoints on the chief rank."""

from pathlib import (
    Path,
)
from typing import (
    Any,
)

import torch
from filelock import (
    FileLock,
)

from deepmd.dpmodel.train.checkpoint import (
    CHECKPOINT_WORKSPACE,
    build_checkpoint_stores,
    staged_checkpoint,
)
from deepmd.pt_expt.train.ema import (
    get_ema_checkpoint_prefix,
)


class TorchCheckpointManager:
    """Own periodic, EMA and validation checkpoint publication."""

    def __init__(self, training: dict, num_steps: int, rank: int) -> None:
        self.rank = rank
        self.regular, self.ema = build_checkpoint_stores(
            training,
            num_steps=num_steps,
            ema_prefix=get_ema_checkpoint_prefix(
                training.get("save_ckpt", "model.ckpt")
            ),
            rank=rank,
            local_pointer=True,
        )
        for store in (self.regular, self.ema):
            store.validate_family()
        self.best_dir = (
            self.regular.directory / (self.regular.prefix.name + ".best")
            if training.get("save_dir")
            else self.regular.prefix.parent
        )

    def in_workspace(self, path: Path, *validation_dirs: Path) -> bool:
        """Check the reserved directories for periodic and validation saves."""
        directories = set(validation_dirs)
        for store in (self.regular, self.ema):
            directories.update(alias.parent for alias in store.aliases)
            if store.pointer_file is not None:
                directories.add(store.pointer_file.parent)
        return any(
            path.is_relative_to((directory / CHECKPOINT_WORKSPACE).resolve())
            for directory in directories
        )

    def save(
        self,
        state: dict[str, Any],
        step: int,
        *,
        ema: bool,
        destination: Path | None = None,
    ) -> None:
        """Publish periodic state or a validation snapshot outside retention."""
        if self.rank != 0:
            return
        store = self.ema if ema else self.regular
        publication = (
            store.publication(step)
            if destination is None
            else staged_checkpoint(destination, family=store.latest.name)
        )
        directory = store.directory if destination is None else destination.parent
        workspace = directory / CHECKPOINT_WORKSPACE
        workspace.mkdir(parents=True, exist_ok=True)
        with (
            FileLock(str(workspace / (store.latest.name + ".lock"))),
            publication as staged,
        ):
            torch.save(state, staged)
