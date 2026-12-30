# SPDX-License-Identifier: LGPL-3.0-or-later
"""Plan optimizer roles before distribution and bind them to live parameters."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_optimizer_state_dict,
)
from torch.distributed.optim import (
    ZeroRedundancyOptimizer,
)

from .hybrid_muon import (
    HybridMuonOptimizer,
    parameter_roles,
    validate_muon_group,
)
from .zero import (
    load_optimizer_state,
)

if TYPE_CHECKING:
    from .distributed import (
        ShardingPolicy,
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

    def _validate_slots(
        self, wrapper: torch.nn.Module, kind: str, checkpoint: dict[str, Any]
    ) -> None:
        """Check all populated slots before ranks select their local partition."""
        group = checkpoint["param_groups"][0]
        state = checkpoint["state"]
        if self.optimizer_class is HybridMuonOptimizer:
            roles = dict(zip(wrapper.parameters(), self.roles, strict=True))
            validate_muon_group(wrapper.parameters(), roles, group, state)
        else:
            required = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("amsgrad", False):
                required.add("max_exp_avg_sq")
            for slot, values in state.items():
                missing = required - values.keys()
                if missing:
                    raise ValueError(
                        f"Missing {kind} state for slot {slot}: {sorted(missing)}"
                    )

        moments = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer")
        for slot, (name, parameter) in zip(
            group["params"], wrapper.named_parameters(), strict=True
        ):
            values = state.get(slot, {})
            for moment in moments:
                if moment not in values:
                    continue
                value = values[moment]
                if isinstance(value, torch.Tensor) and value.shape == parameter.shape:
                    continue
                raise ValueError(
                    f"Invalid optimizer {moment} for {name!r}. "
                    f"Expected a tensor of shape {tuple(parameter.shape)}, "
                    f"got {getattr(value, 'shape', type(value))}."
                )

    def bind(
        self,
        wrapper: torch.nn.Module,
        params: list[torch.Tensor],
        sharding: ShardingPolicy,
        *,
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
            if (
                uniform
                and not sharding.shards_parameters
                and params[0].is_cuda
                and params[0].is_floating_point()
            ):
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
                use_foreach=False if sharding.shards_parameters else None,
            )

        if sharding.shards_only_optimizer_state:
            optimizer = ZeroRedundancyOptimizer(
                params,
                parameters_as_bucket_view=uniform,
                optimizer_class=optimizer_class,
                **options,
            )
            local = optimizer.optim
        else:
            optimizer = local = optimizer_class(params, **options)
        if isinstance(local, HybridMuonOptimizer):
            # ZeRO stores constructor keywords in the checkpoint's parameter
            # groups. The binding belongs only to the live local optimizer.
            local.bind_parameters(params, self.roles, multiple_tasks=multiple_tasks)
        if self.checkpoint is not None:
            _restore_optimizer(wrapper, optimizer, sharding, self.checkpoint)
        for group in optimizer.param_groups:
            group["initial_lr"] = initial_lr
        if (
            isinstance(local, HybridMuonOptimizer)
            and not sharding.shards_parameters
            and device.type == "cuda"
            and gradient_max_norm > 0
        ):
            return optimizer, local
        return optimizer, None


def _restore_optimizer(
    wrapper: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    sharding: ShardingPolicy,
    checkpoint: dict[str, Any],
) -> None:
    """Restore only the slots populated when the checkpoint was recorded."""
    if sharding.shards_only_optimizer_state:
        load_optimizer_state(optimizer, checkpoint)
        return
    # An overflow before the first update leaves no state to shard.
    # Distributed checkpoint loading would run a dummy update and advance
    # Adam's first real step.
    saved = checkpoint["state"]
    if not sharding.shards_parameters or not saved:
        optimizer.load_state_dict(checkpoint)
        return

    # Distributed checkpoint loading associates each moment with a named
    # DTensor. Replicated and ZeRO-1 checkpoints store ordered integer IDs.
    groups = checkpoint["param_groups"]
    if isinstance(next(iter(saved)), int):
        names = [name for name, _ in wrapper.named_parameters()]
        saved = {names[slot]: state for slot, state in saved.items()}
        groups = [
            dict(group, params=[names[slot] for slot in group["params"]])
            for group in groups
        ]
    inactive = [p for name, p in wrapper.named_parameters() if name not in saved]
    # Distributed loading initializes absent slots with a dummy step. Only
    # options from construction or the checkpoint belong to a restored group.
    group_keys = [
        live.keys() | saved_group.keys()
        for live, saved_group in zip(optimizer.param_groups, groups, strict=True)
    ]
    set_optimizer_state_dict(
        wrapper,
        optimizer,
        optim_state_dict={"state": saved, "param_groups": groups},
        options=StateDictOptions(
            full_state_dict=True, broadcast_from_rank0=True, strict=not inactive
        ),
    )
    for live, keys in zip(optimizer.param_groups, group_keys, strict=True):
        for key in live.keys() - keys:
            del live[key]
    for parameter in inactive:
        optimizer.state.pop(parameter, None)
