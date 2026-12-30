# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construct and restore an optimizer after distribution of the model."""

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

from deepmd.train.zero import (
    load_optimizer_state,
)

from .hybrid_muon import (
    HybridMuonOptimizer,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.train.sharding import (
        ShardingPolicy,
    )


def create_optimizer(
    wrapper: torch.nn.Module,
    params: list[torch.Tensor],
    config: dict[str, Any],
    sharding: ShardingPolicy,
    *,
    initial_lr: float,
    roles: Sequence[str],
    multiple_tasks: bool,
    checkpoint: dict[str, Any] | None = None,
) -> torch.optim.Optimizer:
    """Bind the model's parameter order, update policy and checkpoint slots.

    The parameter list contains the live distributed tensors in module order.
    The HybridMuon roles follow the same order before parameter sharding.
    """
    kind = config.get("type", "Adam")
    classes = {
        "Adam": torch.optim.Adam,
        "AdamW": torch.optim.AdamW,
        "HybridMuon": HybridMuonOptimizer,
    }
    if kind not in classes:
        raise ValueError(f"Unsupported optimizer type: {kind}")
    optimizer_class = classes[kind]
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
            # Several foreach operations lack DTensor sharding rules.
            use_foreach=False if sharding.shards_parameters else None,
        )

    if sharding.stage == 1:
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
        local.bind_parameters(params, roles, multiple_tasks=multiple_tasks)
        if sharding.enabled and checkpoint is not None:
            # Every rank must inspect the complete record before ZeRO selects
            # its slots or the distributed loader initializes missing moments.
            local.validate_moments(optimizer.param_groups, checkpoint)
    elif checkpoint is not None:
        for slot, state in checkpoint["state"].items():
            missing = {"step", "exp_avg", "exp_avg_sq"} - state.keys()
            if missing:
                raise ValueError(
                    f"Missing {kind} state for slot {slot}: {sorted(missing)}"
                )
    if checkpoint is not None:
        _restore_optimizer(wrapper, optimizer, sharding, checkpoint)
    for group in optimizer.param_groups:
        group["initial_lr"] = initial_lr
    return optimizer


def _restore_optimizer(
    wrapper: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    sharding: ShardingPolicy,
    checkpoint: dict[str, Any],
) -> None:
    """Restore only the slots populated when the checkpoint was recorded."""
    if sharding.stage == 1:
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
    set_optimizer_state_dict(
        wrapper,
        optimizer,
        optim_state_dict={"state": saved, "param_groups": groups},
        options=StateDictOptions(
            full_state_dict=True, broadcast_from_rank0=True, strict=not inactive
        ),
    )
    # The distributed loader initializes every trainable parameter. Partial
    # objectives may never have supplied a gradient for some of them.
    for parameter in inactive:
        optimizer.state.pop(parameter, None)
