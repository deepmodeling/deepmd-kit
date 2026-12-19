# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared optimizer state for Muon variants."""

from typing import (
    Any,
)

import torch
from torch.optim import (
    Optimizer,
)


class MuonOptimizer(Optimizer):
    """Restore the FP32 accumulators used independently of parameter precision."""

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # PyTorch casts floating state to the parameter dtype during loading.
        keys = (
            "exp_avg",
            "exp_avg_sq",
            "v_buffer",
            "bias_correction1",
            "bias_correction2",
            "magma_score",
        )
        saved = state_dict["state"]
        state = {
            i: {k: v for k, v in values.items() if k not in keys}
            for i, values in saved.items()
        }
        super().load_state_dict({**state_dict, "state": state})
        for group, original in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            for param, index in zip(group["params"], original["params"], strict=True):
                values = saved.get(index, {})
                for key in keys:
                    if key in values:
                        self.state[param][key] = values[key].to(
                            device=param.device, dtype=torch.float32
                        )
