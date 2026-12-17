# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared optimizer state for Muon variants."""

from typing import (
    Any,
)

from torch.optim import (
    Optimizer,
)


class MuonOptimizer(Optimizer):
    """Restore the FP32 accumulators used independently of parameter precision."""

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        for state in self.state.values():
            for key in ("exp_avg", "exp_avg_sq", "v_buffer"):
                if key in state:
                    state[key] = state[key].float()
