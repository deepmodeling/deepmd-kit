# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from dataclasses import (
    dataclass,
)


def check_smooth_l1_beta(beta: float) -> bool:
    """Validate the smooth L1 transition point for configuration and direct use."""
    if not 0 <= beta < math.inf:
        raise ValueError(f"Smooth L1 beta must be finite and nonnegative, got {beta}.")
    return True


@dataclass(frozen=True)
class HVPConfig:
    """Hessian-vector product supervision with Cartesian probes."""

    method: str = "exact"
    num_probes: int = 1
    displacement: float | None = None

    def __post_init__(self) -> None:
        if type(self.num_probes) is not int or self.num_probes < 1:
            raise ValueError("loss.hvp.num_probes must be a positive integer")
        if self.method == "exact":
            if self.displacement is not None:
                raise ValueError(
                    "loss.hvp.displacement only applies to finite_difference"
                )
        elif self.method == "finite_difference":
            h = self.displacement
            if type(h) not in (int, float) or not math.isfinite(h) or h <= 0:
                raise ValueError(
                    "finite_difference requires a positive finite loss.hvp.displacement in Å"
                )
        else:
            raise ValueError("loss.hvp.method must be 'exact' or 'finite_difference'")
