# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorBoard events for the chief's learning curve."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

    from deepmd.train.reporting.curve import (
        DisplayInterval,
        TaskResults,
    )


class TensorBoard:
    """Write the same checked observations and timing as the text report."""

    def __init__(self, training: Mapping[str, Any]) -> None:
        self.directory = (
            training.get("tensorboard_log_dir", "log")
            if training.get("tensorboard") and training.get("disp_training", True)
            else None
        )
        self.writer = None

    def open(self, restart_step: int | None, description: str) -> None:
        """Preserve existing events and mark the checkpoint used to resume."""
        from torch.utils.tensorboard import (
            SummaryWriter,
        )

        self.writer = SummaryWriter(log_dir=self.directory)
        self.writer.add_text("train/metrics", description, restart_step or 0)
        if restart_step is not None:
            self.writer.add_text(
                "train/restart", f"Restart from batch {restart_step}", restart_step
            )

    def close(self) -> None:
        writer, self.writer = self.writer, None
        if writer is not None:
            writer.close()

    def write(
        self,
        interval: DisplayInterval,
        learning_rate: float,
        train: TaskResults,
        valid: TaskResults,
    ) -> None:
        """Omit unobserved points and retain measured zeros."""
        if self.writer is None:
            return
        step = interval.display_step
        self.writer.add_scalar("train/learning_rate", learning_rate, step)
        self.writer.add_scalar("train/interval_seconds", interval.wall_time, step)
        for phase, tasks in (("train", train), ("validation", valid)):
            for task, metrics in tasks.items():
                for key, value in (metrics or {}).items():
                    if not math.isnan(value):
                        self.writer.add_scalar(f"{task}/{phase}/{key}", value, step)
