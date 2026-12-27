# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)


def validate_loss_backend(loss: Mapping[str, Any], backend: str | None) -> None:
    """Reject unsupported objectives before registering their labels."""
    if backend not in (None, "pt_expt") and "hvp" in loss:
        raise ValueError(
            "loss.hvp requires the PyTorch Exportable backend (dp --pt-expt train)"
        )
    kind = loss.get("type", "ener")
    if backend == "jax" and kind not in ("ener", "ener_spin", "property"):
        raise RuntimeError(f"unknown loss type {kind}")
    if backend == "tf2":
        if kind == "ener_hess" or loss.get("start_pref_h") or loss.get("limit_pref_h"):
            raise NotImplementedError(
                "TF2 training does not support Hessian or HVP loss."
            )
        if kind not in ("ener", "dos", "tensor", "property"):
            raise ValueError(f"Unsupported loss type for tf2: {kind}")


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
