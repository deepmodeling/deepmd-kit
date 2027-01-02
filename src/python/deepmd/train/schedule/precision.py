# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select the training precision by consumed step."""

from __future__ import (
    annotations,
)

import warnings
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.runtime.precision import (
    ValidationPolicy,
    amp_device_error,
    precision_scope,
)
from deepmd.train.gradients.scaling import (
    LossScaler,
)
from deepmd.train.options.precision import (
    AmpSchedule,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )
    from contextlib import (
        AbstractContextManager,
    )


def validation_settings(
    params: Mapping[str, Any], *, enable_compile: bool
) -> ValidationPolicy:
    """Resolve validation options independently of inference environment variables."""
    return ValidationPolicy(
        compiled_infer=enable_compile and params.get("compiled_infer", False),
        matmul_precision="high" if params.get("tf32_infer") else "highest",
        amp_infer=params.get("amp_infer", False),
    )


class TrainingAmpPolicy:
    """Resolve the active training precision from an absolute step number."""

    def __init__(self, spec: str | None, device: torch.device) -> None:
        self._schedule = AmpSchedule.parse(spec)
        self._device = device
        self.cutoff_step = 0
        self.dtype: torch.dtype | None = None
        self.scaler: LossScaler | None = None
        mode = self._schedule.mode
        if mode is None:
            return
        if device.type != "cuda":
            warnings.warn(
                "training.enable_amp requires CUDA. Training uses full precision.",
                stacklevel=2,
            )
            self.dtype = torch.float32
            return
        self.dtype = torch.bfloat16 if mode == "bf16" else torch.float16
        if error := amp_device_error(self.dtype, device):
            raise ValueError(f"training.enable_amp: {error}")

    def bind_steps(self, num_steps: int) -> None:
        """Bind the cutoff to the synchronized training length."""
        if self.dtype in (torch.bfloat16, torch.float16):
            self.cutoff_step = self._schedule.cutoff_step(num_steps)

    def set_step(self, step: int) -> None:
        """Select the initial or final precision on a monotonically increasing schedule."""
        if self.dtype is not None and step >= self.cutoff_step:
            self.dtype = torch.float32
        if self.dtype is torch.float16:
            if self.scaler is None:
                self.scaler = LossScaler(self._device)
        else:
            self.scaler = None

    def restore(self, state: dict[str, Any] | None) -> None:
        """Restore the scale only when the resumed step uses FP16."""
        if state is not None and self.scaler is not None:
            self.scaler.load_state_dict(state)

    def applied(self) -> AbstractContextManager:
        """Expose the current precision through the training forward and pullback."""
        return precision_scope(self.dtype)
