# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorBoard events for distributed training and chief-only validation."""

from __future__ import (
    annotations,
)

import time
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch.distributed as dist

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )


class TensorBoard:
    """Group training metrics by sampled task before writing on rank zero."""

    def __init__(self, training: Mapping[str, Any], rank: int, world_size: int) -> None:
        self.rank = rank
        self.world_size = world_size
        self.directory = (
            training.get("tensorboard_log_dir", "log")
            if training.get("tensorboard")
            else None
        )
        self.frequency = training.get("tensorboard_freq", 1)
        if self.directory is not None and self.frequency < 1:
            raise ValueError("tensorboard_freq must be positive")
        self.writer = None

    def open(self, start_step: int) -> None:
        """Keep events through the last batch consumed before a restart."""
        if self.directory is None or self.rank != 0:
            return
        from torch.utils.tensorboard import (
            SummaryWriter,
        )

        self._last_event_time = time.monotonic()
        self.writer = SummaryWriter(log_dir=self.directory, purge_step=start_step + 1)

    def close(self) -> None:
        writer, self.writer = self.writer, None
        if writer is not None:
            writer.close()

    def should_write(self, step: int) -> bool:
        """Decide on every rank before materializing device metrics on the host."""
        return self.directory is not None and (step == 1 or step % self.frequency == 0)

    def write_train(
        self, task_key: str, step: int, metrics: dict[str, float], lr: float
    ) -> None:
        records = [(task_key, metrics)]
        if self.world_size > 1:
            records = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object((task_key, metrics), records, dst=0)
        if self.writer is None:
            return
        grouped = {}
        for task, values in records:
            for key, value in values.items():
                grouped.setdefault((task, key), []).append(value)
        for (task, key), samples in grouped.items():
            self.writer.add_scalar(f"{task}/train/{key}", np.mean(samples), step)
        self.writer.add_scalar("train/learning_rate", lr, step)
        now = time.monotonic()
        self.writer.add_scalar(
            "train/interval_seconds", now - self._last_event_time, step
        )
        self._last_event_time = now

    def write_validation(
        self, task: str, step: int, metrics: Mapping[str, float]
    ) -> None:
        """Write the chief's validation results at each display boundary."""
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(f"{task}/validation/{key}", value, step)
