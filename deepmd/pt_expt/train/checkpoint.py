# SPDX-License-Identifier: LGPL-3.0-or-later
"""Serialize PyTorch Exportable checkpoints on the chief rank."""

import logging
from contextlib import (
    ExitStack,
)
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

log = logging.getLogger(__name__)


class TorchCheckpointManager:
    """Own periodic, EMA and validation checkpoint publication."""

    def __init__(
        self,
        training: dict,
        num_steps: int,
        rank: int,
        *,
        restart_model: str | Path | None = None,
    ) -> None:
        self.rank = rank
        self.restart_model = Path(restart_model).resolve() if restart_model else None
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
        source = self.restart_model
        self.ema_restart_model = source
        if source is not None:
            if source.name == self.regular.latest.name:
                source = (
                    self.regular.matching_checkpoint(source, source.parent) or source
                )
                self.restart_model = source
            step = self.regular.step_of(source)
            if step is not None:
                self.ema_restart_model = source.with_name(self.ema.path_for(step).name)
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
            store.publication(
                step,
                restart_model=self.ema_restart_model if ema else self.restart_model,
            )
            if destination is None
            else staged_checkpoint(destination, family=store.latest.name)
        )
        targets = store.aliases if destination is None else (destination,)
        lock_paths = {
            target.parent.resolve()
            / CHECKPOINT_WORKSPACE
            / (store.latest.name + ".lock")
            for target in targets
        }
        if destination is None and store.pointer_file is not None:
            pointer = store.pointer_file
            lock_paths.add(
                pointer.parent.resolve()
                / CHECKPOINT_WORKSPACE
                / (pointer.name + ".lock")
            )
        with ExitStack() as locks:
            # Consistent ordering prevents deadlock for overlapping output sets.
            for lock in sorted(lock_paths):
                lock.parent.mkdir(parents=True, exist_ok=True)
                locks.enter_context(FileLock(str(lock)))
            with publication as staged:
                torch.save(state, staged)
        if destination is None and not ema:
            log.info("Saved model to %s", store.path_for(step))
