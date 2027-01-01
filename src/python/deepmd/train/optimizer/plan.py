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

from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.train.optimizer.adam import (
    WeightedAdam,
    WeightedAdamW,
)
from deepmd.train.optimizer.hybrid_muon import (
    HybridMuonOptimizer,
    parameter_roles,
    shared_parameter_roles,
    validate_muon_group,
)
from deepmd.train.optimizer.state import (
    agree_on_state,
    checkpoint_scalar,
    load_local_state,
    update_flags,
    validate_moments,
    validate_row_steps,
)
from deepmd.train.optimizer.zero import (
    ShardedOptimizer,
    load_optimizer_state,
)
from deepmd.train.options.optimizer import (
    validate_adam_coefficients,
)


class OptimizerPlan:
    """Select parameter roles and validate the complete state before sharding."""

    def __init__(
        self,
        wrapper: torch.nn.Module,
        config: dict[str, Any],
        *,
        checkpoint: dict[str, Any] | None = None,
        selected_rows: dict[torch.Tensor, tuple[int, ...]] | None = None,
    ) -> None:
        kind = config.get("type", "Adam")
        classes = {
            "Adam": torch.optim.Adam,
            "AdamW": torch.optim.AdamW,
            "HybridMuon": HybridMuonOptimizer,
        }
        if kind not in classes:
            raise ValueError(f"Unsupported optimizer type: {kind}")
        self.selected_rows = {} if selected_rows is None else selected_rows
        self.optimizer_class = classes[kind]
        self.config = config
        self.checkpoint = checkpoint
        self.roles: tuple[str, ...] = ()
        if self.optimizer_class is HybridMuonOptimizer:
            if isinstance(wrapper, TaskModels) and wrapper.multi_task:
                # The restored group controls delayed activations as well
                # as parameters with populated moments.
                mode = config["muon_mode"]
                if checkpoint is not None:
                    (group,) = checkpoint["param_groups"]
                    if "muon_mode" not in group:
                        raise ValueError(
                            "Expected a HybridMuon optimizer parameter group"
                        )
                    mode = group["muon_mode"]
                self.roles = shared_parameter_roles(wrapper.model, mode)
            else:
                self.roles = parameter_roles(wrapper)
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
            validate_muon_group(
                wrapper.parameters(), roles, group, state, self.selected_rows
            )
            return
        if not {"betas", "eps", "weight_decay"}.issubset(group):
            raise ValueError(f"Expected optimizer parameter group for {kind}")
        validate_adam_coefficients(
            kind,
            betas=group["betas"],
            eps=group["eps"],
            weight_decay=group["weight_decay"],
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
            if parameter in self.selected_rows:
                validate_row_steps(parameter, slot, values)
                validate_moments(parameter, slot, values)
                continue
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

        Each rank owns the complete model. ZeRO partitions optimizer slots
        and broadcasts updated parameters to the other ranks.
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
            # CUDA Adam kernels can square a gradient before applying its
            # weight, or round a coefficient to one before bias correction.
            # Use the same weighted tensor update for dense and routed rows.
            if device.type == "cuda" or self.selected_rows:
                optimizer_class = (
                    WeightedAdamW
                    if optimizer_class is torch.optim.AdamW
                    else WeightedAdam
                )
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
            optimizer = ShardedOptimizer(
                params,
                parameters_as_bucket_view=uniform,
                optimizer_class=optimizer_class,
                **options,
            )
            local = optimizer.optim
        else:
            optimizer = local = optimizer_class(params, **options)
        if isinstance(local, (WeightedAdam, WeightedAdamW)):
            local.selected_rows = self.selected_rows
        checkpoint = self.checkpoint
        if isinstance(local, HybridMuonOptimizer):
            # ZeRO stores constructor keywords in the checkpoint's parameter
            # groups. The binding belongs only to the live local optimizer.
            local.bind_parameters(
                params,
                self.roles,
                multiple_tasks=multiple_tasks,
                selected_rows=self.selected_rows,
            )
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
        if (
            isinstance(local, HybridMuonOptimizer)
            and not self.selected_rows
            and device.type == "cuda"
            and gradient_max_norm > 0
            # Only lower-precision gradients have a squared range covered
            # by FP64, so a non-finite scaled norm identifies AMP overflow.
            and all(p.dtype != torch.float64 for p in params if p.requires_grad)
        ):
            return optimizer, local
        return optimizer, None


def apply_update(optimizer: torch.optim.Optimizer, *, synchronize: bool) -> None:
    """Commit an update only after all owners have checked their local state."""
    if isinstance(optimizer, ShardedOptimizer):
        optimizer.step()
    elif synchronize:
        device = optimizer.param_groups[0]["params"][0].device
        with agree_on_state(device, None) as status:
            optimizer.step()
            for flag in update_flags(optimizer):
                status |= flag.to(device, non_blocking=True)
    else:
        optimizer.step()
        if any(update_flags(optimizer)):
            raise FloatingPointError(
                "Non-finite weight or optimizer state after update"
            )
