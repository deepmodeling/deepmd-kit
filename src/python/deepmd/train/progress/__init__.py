# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training checkpoints, reader cursors and random streams."""

from __future__ import (
    annotations,
)

import hashlib
from contextlib import (
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from pathlib import (
        Path,
    )
    from typing import (
        BinaryIO,
    )

EMA_CHECKPOINT_KEY = "ema"


@dataclass(frozen=True)
class PublishedCheckpoint:
    """Numbered online checkpoint and SHA-256 digest of the published bytes."""

    path: Path
    sha256: str

    @contextmanager
    def open(self) -> Iterator[BinaryIO]:
        """Verify the same file handle that the downstream reader consumes."""
        with self.path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"Checkpoint contents changed at {self.path}.")
            stream.seek(0)
            yield stream


@dataclass(frozen=True)
class TrainingResult:
    """Committed clocks and ordered task identities at the end of training.

    An unnamed model has one task identified by None. Named tasks keep
    their model keys in declaration order, including a task named "Default".
    A run without new batches does not publish a final checkpoint.
    """

    batches_consumed: int
    updates_applied: int
    final_checkpoint: PublishedCheckpoint | None
    tasks: tuple[str | None, ...]
