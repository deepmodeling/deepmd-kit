# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adam updates with weighted second moments and independent row clocks."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


def update_moments(
    exp_avgs: list[torch.Tensor],
    exp_avg_sqs: list[torch.Tensor],
    grads: list[torch.Tensor],
    beta1: float,
    beta2: float,
) -> None:
    """Update Adam first/second moment estimates, foreach-accelerated when safe.

    exp_avg  = beta1 * exp_avg  + (1 - beta1) * grad
    exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
    """
    # Weight one gradient factor before multiplying. The weighted
    # second moment can fit in FP32 even when the raw square does not.
    if len(exp_avgs) > 1:
        torch._foreach_lerp_(exp_avgs, grads, 1.0 - beta1)
        torch._foreach_mul_(exp_avg_sqs, beta2)
        weighted = torch._foreach_mul(grads, 1.0 - beta2)
        torch._foreach_addcmul_(exp_avg_sqs, weighted, grads)
    else:
        for avg, sq, g in zip(exp_avgs, exp_avg_sqs, grads, strict=True):
            avg.lerp_(g, 1.0 - beta1)
            sq.mul_(beta2).addcmul_(g * (1.0 - beta2), g)


class _WeightedUpdates:
    """Accumulate weighted squares for the active Adam parameter views.

    Whole parameters retain PyTorch's slot initialization and checkpoint
    layout. Element banks remain indivisible during sharding. Their active
    rows supply views of the values, gradients, moments and step counters.
    """

    selected_rows: dict[torch.Tensor, tuple[int, ...]] | None = None

    def _init_group(
        self,
        group: dict[str, Any],
        params_with_grad: list[torch.Tensor],
        grads: list[torch.Tensor],
        exp_avgs: list[torch.Tensor],
        exp_avg_sqs: list[torch.Tensor],
        max_exp_avg_sqs: list[torch.Tensor],
        state_steps: list[torch.Tensor],
    ) -> bool:
        dense = group
        if self.selected_rows:
            dense = {
                **group,
                "params": [p for p in group["params"] if p not in self.selected_rows],
            }
        complex_params = super()._init_group(
            dense,
            params_with_grad,
            grads,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
        )
        if not self.selected_rows:
            return complex_params
        for p in group["params"]:
            if p.grad is None or p not in self.selected_rows:
                continue
            state = self.state[p]
            if not state:
                state["step"] = torch.zeros(len(p), dtype=torch.float32, device="cpu")
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
                if group["amsgrad"]:
                    state["max_exp_avg_sq"] = torch.zeros_like(p)
            for row in self.selected_rows[p]:
                params_with_grad.append(p[row])
                grads.append(p.grad[row])
                exp_avgs.append(state["exp_avg"][row])
                exp_avg_sqs.append(state["exp_avg_sq"][row])
                if group["amsgrad"]:
                    max_exp_avg_sqs.append(state["max_exp_avg_sq"][row])
                state_steps.append(state["step"][row])
        return complex_params

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Advance active rows and ordinary parameters with the same equations."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, avgs, squares, maxima, steps = [], [], [], [], [], []
            self._init_group(group, params, grads, avgs, squares, maxima, steps)
            if not params:
                continue
            rate, decay = group["lr"], group["weight_decay"]
            if group["maximize"]:
                grads = torch._foreach_neg(grads)
            if group["decoupled_weight_decay"]:
                if decay:
                    torch._foreach_mul_(params, 1.0 - rate * decay)
            elif decay:
                grads = torch._foreach_add(grads, params, alpha=decay)
            b1, b2 = group["betas"]
            update_moments(avgs, squares, grads, b1, b2)
            if maxima:
                torch._foreach_maximum_(maxima, squares)
                squares = maxima
            # As in non-capturable Adam, scalar clocks remain on the host.
            # Use the original coefficient precision for bias correction.
            torch._foreach_add_(steps, 1.0)
            clocks = torch.stack(steps).tolist()
            rates = [-rate / (1 - b1**t) for t in clocks]
            roots = [math.sqrt(1 - b2**t) for t in clocks]
            denom = torch._foreach_sqrt(squares)
            torch._foreach_div_(denom, roots)
            torch._foreach_add_(denom, group["eps"])
            torch._foreach_addcdiv_(params, avgs, denom, rates)
        return loss


class WeightedAdam(_WeightedUpdates, torch.optim.Adam):
    """Adam with coupled weight decay."""


class WeightedAdamW(_WeightedUpdates, torch.optim.AdamW):
    """Adam with decoupled weight decay."""
