# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training collectives and model distribution."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    import torch

    from .element_rows import (
        ElementRowReduction,
    )
    from .sharding import (
        ShardingPolicy,
    )
    from .wrapper import (
        ModelWrapper,
    )


def run_on_chief(
    action: Callable[[], None],
    *,
    is_chief: bool,
    synchronize_failure: Callable[[bool], bool] | None,
    operation: str,
) -> None:
    """Run a chief-only action and publish its outcome before the next collective.

    The chief preserves the original exception and traceback. Other ranks
    receive the failure flag even if the action exits before returning.
    """
    completed = False
    try:
        if is_chief:
            action()
        completed = True
    finally:
        if synchronize_failure is not None:
            failed = synchronize_failure(not completed)
            if failed and completed:
                raise RuntimeError(
                    f"Rank 0 failed during {operation}; see rank-0 logs."
                )


def broadcast_model_stat(model: torch.nn.Module) -> None:
    """Broadcast the calibrated parameters and buffers from the chief."""
    import torch.distributed as dist

    for parameter in model.parameters():
        dist.broadcast(parameter.data, src=0)
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)


def _may_have_unused_parameters(wrapper: ModelWrapper) -> bool:
    """Determine whether a backward pass can omit trainable parameters."""
    from deepmd.dpmodel.loss import (
        EnergyLoss,
        UniMolLoss,
    )
    from deepmd.dpmodel.model.expert_merge import (
        learned_atomic_models,
    )

    if len(wrapper.tasks) > 1:
        return True
    task = next(iter(wrapper.tasks.values()))
    if isinstance(task.loss, UniMolLoss):
        return not task.loss.uses_all_heads
    # Energy derivatives can omit coordinate-independent offsets.
    if isinstance(task.loss, EnergyLoss) and not (task.loss.has_e or task.loss.has_ae):
        return True
    # Only a physical energy head consumes the descriptor's site energy.
    return any(
        part.descriptor.has_additive_energy()
        and not part.fitting_output_def().is_energy()
        for part in learned_atomic_models(task.model.atomic_model)
    )


def distribute(
    wrapper: ModelWrapper,
    sharding: ShardingPolicy,
) -> tuple[torch.nn.Module, ElementRowReduction | None]:
    """Wrap replicas in DDP or shard the registered model parameters in place."""
    import torch
    import torch.distributed as dist

    from deepmd.dpmodel.model.expert_merge import (
        element_banks,
    )
    from deepmd.execution.runtime import (
        env,
    )
    from deepmd.train.element_rows import (
        ElementRowReduction,
    )

    local_rank = None
    if env.DEVICE.type == "cuda":
        from deepmd.execution.runtime.env import (
            LOCAL_RANK,
        )

        local_rank = LOCAL_RANK
        torch.cuda.set_device(local_rank)

    if not sharding.shards_parameters:
        kwargs: dict[str, Any] = {
            "find_unused_parameters": _may_have_unused_parameters(wrapper),
            "gradient_as_bucket_view": True,
        }
        if local_rank is not None:
            kwargs |= {"device_ids": [local_rank], "output_device": local_rank}
        replica = torch.nn.parallel.DistributedDataParallel(wrapper, **kwargs)
        # The element banks of an MoE hold most of the parameters, and a
        # step trains the rows of the elements in its batches alone.
        components = [
            component
            for model in wrapper.model.values()
            for component in element_banks(model)
        ]
        rows = None
        if components:
            rows = ElementRowReduction(components, env.DEVICE)
            replica.register_comm_hook(None, rows.hook)
        return replica, rows

    try:
        from torch.distributed.fsdp import (
            fully_shard,
        )
    except ImportError as error:
        raise RuntimeError(
            "training.zero_stage>=2 requires FSDP2 "
            "(``torch.distributed.fsdp.fully_shard``), which is missing "
            f"from PyTorch {torch.__version__}. Set training.zero_stage "
            "to 0 or 1 to stay on the DDP / ZeRO-1 path."
        ) from error
    # Unlike the DDP constructor, FSDP2 does not broadcast: the ranks have
    # to already agree on the weights before they are cut into shards.
    for tensor in (*wrapper.parameters(), *wrapper.buffers()):
        dist.broadcast(tensor.data, src=0)
    return fully_shard(
        wrapper,
        reshard_after_forward=sharding.reshards_after_forward,
    ), None
