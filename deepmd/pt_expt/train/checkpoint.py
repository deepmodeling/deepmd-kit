# SPDX-License-Identifier: LGPL-3.0-or-later
"""Publish PyTorch Exportable checkpoints and their restart paths."""

import os
import shutil
import tempfile
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.train.checkpoint import (
    CheckpointStore,
)


@contextmanager
def _staged_path(path: Path) -> Iterator[Path]:
    """Keep the previous file visible until the replacement is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        yield staged
        os.replace(staged, path)


def write_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Write a training or validation checkpoint atomically."""
    with _staged_path(path) as staged:
        torch.save(state, staged)


def latest_paths(store: CheckpointStore) -> list[Path]:
    """Return the restart aliases in the working and checkpoint directories."""
    name = store.prefix.name + store.suffix
    return sorted({store.prefix.parent / name, store.directory / name})


def publish_checkpoint(store: CheckpointStore, path: Path) -> None:
    """Publish the restart aliases before retiring older checkpoints."""
    for latest in latest_paths(store):
        with _staged_path(latest) as staged:
            if os.name == "nt":
                shutil.copyfile(path, staged)
            else:
                staged.symlink_to(
                    os.path.relpath(path.resolve(), latest.parent.resolve())
                )
    if store.pointer_file is not None:
        with _staged_path(store.pointer_file) as staged:
            staged.write_text(str(path))
    store.prune(path)
