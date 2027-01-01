# SPDX-License-Identifier: LGPL-3.0-or-later
"""Plan optimizer roles before distribution and bind them to live parameters."""

from __future__ import (
    annotations,
)

import math
from typing import (
    Any,
)

import torch
from torch.distributed.optim import (
    ZeroRedundancyOptimizer,
)

from deepmd.config.optimization import (
    validate_adam_coefficients,
)

from .hybrid_muon import (
    HybridMuonOptimizer,
    parameter_roles,
    validate_muon_group,
)
from .optimizer_state import (
    checkpoint_scalar,
    load_local_state,
    validate_moments,
)
from .zero import (
    load_optimizer_state,
)


class OptimizerPlan:
    """Select parameter roles and validate the complete state before sharding."""

    def __init__(
        self,
        wrapper: torch.nn.Module,
        config: dict[str, Any],
        *,
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        kind = config.get("type", "Adam")
        classes = {
            "Adam": torch.optim.Adam,
            "AdamW": torch.optim.AdamW,
            "HybridMuon": HybridMuonOptimizer,
        }
        if kind not in classes:
            raise ValueError(f"Unsupported optimizer type: {kind}")
        self.optimizer_class = classes[kind]
        self.config = config
        self.checkpoint = checkpoint
        self.roles = (
            parameter_roles(wrapper)
            if self.optimizer_class is HybridMuonOptimizer
            else ()
        )
        if checkpoint is not None:
            self._validate_slots(wrapper, kind, checkpoint)
        if self.optimizer_class is not HybridMuonOptimizer:
            eps = (
                checkpoint["param_groups"][0]["eps"]
                if checkpoint is not None
                else config["adam_eps"]
            )
            for dtype in {p.dtype for p in wrapper.parameters() if p.requires_grad}:
                value = torch.tensor(eps, dtype=dtype, device="cpu").item()
                if not 0 < value < math.inf:
                    raise ValueError(
                        f"adam_eps={eps} must be finite and positive in {dtype}. "
                        "Use a representable epsilon or FP32 parameters with enable_amp."
                    )

    def _validate_slots(
        self, wrapper: torch.nn.Module, kind: str, checkpoint: dict[str, Any]
    ) -> None:
        """Check all populated slots before ranks select their local partition."""
        group = checkpoint["param_groups"][0]
        state = checkpoint["state"]
        if self.optimizer_class is HybridMuonOptimizer:
            roles = dict(zip(wrapper.parameters(), self.roles, strict=True))
            validate_muon_group(wrapper.parameters(), roles, group, state)
            return
        if not {"betas", "eps", "weight_decay"}.issubset(group):
            raise ValueError(f"Expected optimizer parameter group for {kind}")
        validate_adam_coefficients(
            betas=group["betas"], eps=group["eps"], weight_decay=group["weight_decay"]
        )
        # Older checkpoints omit this flag. The two algorithms otherwise
        # share a slot layout but differ in how they apply weight decay.
        if "decoupled_weight_decay" in group and group["decoupled_weight_decay"] != (
            kind == "AdamW"
        ):
            raise ValueError(
                f"Checkpoint weight decay rule is incompatible with {kind}"
            )
        required = {"step", "exp_avg", "exp_avg_sq"}
        if group.get("amsgrad", False):
            required.add("max_exp_avg_sq")
        for slot, parameter in zip(group["params"], wrapper.parameters(), strict=True):
            if slot not in state:
                continue
            values = state[slot]
            missing = required - values.keys()
            if missing:
                raise ValueError(
                    f"Missing {kind} state for slot {slot}: {sorted(missing)}"
                )
            step = checkpoint_scalar(values["step"], f"{kind} step for slot {slot!r}")
            if step < 0 or not step.is_integer():
                raise ValueError(
                    f"Expected a nonnegative integer {kind} step for slot {slot!r}, got {step}"
                )
            validate_moments(parameter, slot, values)

    def bind(
        self,
        params: list[torch.Tensor],
        *,
        shard_optimizer: bool,
        initial_lr: float,
        multiple_tasks: bool,
        gradient_max_norm: float,
        device: torch.device,
    ) -> tuple[torch.optim.Optimizer, HybridMuonOptimizer | None]:
        """Return the distributed optimizer and the local consumer of deferred clipping.

        A rank can own only part of the model. All ranks must still agree
        on loss scaling and participate in the ZeRO broadcast on skipped steps.
        """
        config = self.config
        optimizer_class = self.optimizer_class
        betas = (float(config["adam_beta1"]), float(config["adam_beta2"]))
        options: dict[str, Any] = {
            "lr": initial_lr,
            "weight_decay": float(config["weight_decay"]),
        }
        # ZeRO chooses the bucket dtype from every parameter in the partition,
        # including frozen tensors which contribute no storage to the bucket.
        uniform = len({(p.device, p.dtype) for p in params}) == 1
        if optimizer_class is not HybridMuonOptimizer:
            options.update(betas=betas, eps=float(config["adam_eps"]))
            if uniform and params[0].is_cuda and params[0].is_floating_point():
                options["fused"] = True
        else:
            options.update(
                adam_betas=betas,
                momentum=float(config["momentum"]),
                lr_adjust=float(config["lr_adjust"]),
                lr_adjust_coeff=float(config["lr_adjust_coeff"]),
                muon_mode=str(config["muon_mode"]),
                enable_gram=bool(config["enable_gram"]),
                flash_muon=bool(config["flash_muon"]),
                magma_muon=bool(config["magma_muon"]),
            )

        if shard_optimizer:
            optimizer = ZeroRedundancyOptimizer(
                params,
                parameters_as_bucket_view=uniform,
                optimizer_class=optimizer_class,
                **options,
            )
            local = optimizer.optim
        else:
            optimizer = local = optimizer_class(params, **options)
        checkpoint = self.checkpoint
        if isinstance(local, HybridMuonOptimizer):
            # ZeRO stores constructor keywords in the checkpoint's parameter
            # groups. The binding belongs only to the live local optimizer.
            local.bind_parameters(params, self.roles, multiple_tasks=multiple_tasks)
        elif checkpoint is not None:
            # Adam's implementation and step-counter placement depend on
            # the live device and partition. Restore the mathematical
            # options without replacing the backend chosen at construction.
            (group,) = checkpoint["param_groups"]
            execution = {
                key: local.param_groups[0][key]
                for key in ("fused", "foreach", "capturable")
            }
            checkpoint = {**checkpoint, "param_groups": [group | execution]}
        if checkpoint is not None:
            if shard_optimizer:
                load_optimizer_state(optimizer, checkpoint)
            else:
                load_local_state(optimizer, checkpoint)
        for group in optimizer.param_groups:
            group["initial_lr"] = initial_lr
        if (
            isinstance(local, HybridMuonOptimizer)
            and device.type == "cuda"
            and gradient_max_norm > 0
        ):
            return optimizer, local
        return optimizer, None
