# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training collectives and model distribution."""

import os
from collections.abc import (
    Callable,
    Iterator,
    Mapping,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
)

import torch
import torch.distributed as dist

from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.runtime.target import (
    cuda_device,
)


@contextmanager
def rank_operation(operation: str) -> Iterator[None]:
    """Report rank-local failures before the next collective."""
    from deepmd.execution.runtime import (
        env,
    )

    if not dist.is_initialized():
        yield
        return
    world_size = dist.get_world_size()
    completed = False
    try:
        yield
        completed = True
    finally:
        failed = torch.tensor(
            world_size if completed else dist.get_rank(),
            device=env.DEVICE,
            dtype=torch.int64,
        )
        dist.all_reduce(failed, op=dist.ReduceOp.MIN)
        if completed and (rank := int(failed)) < world_size:
            raise ValueError(f"Rank {rank} failed to {operation}.")


def check_replicas(module: torch.nn.Module, settings: Mapping[str, Any]) -> None:
    """Verify that every rank uses the same tensors and update rules."""

    def layout(items: Iterator[tuple[str, torch.Tensor]]) -> list[tuple]:
        aliases: dict[torch.Tensor, int] = {}
        return [
            (
                name,
                aliases.setdefault(value, len(aliases)),
                value.shape,
                value.dtype,
                value.device.type,
                value.requires_grad,
            )
            for name, value in items
        ]

    local = {
        **settings,
        "parameters": layout(module.named_parameters(remove_duplicate=False)),
        "buffers": layout(module.named_buffers(remove_duplicate=False)),
    }
    check_settings(local)


def check_settings(local: Mapping[str, Any]) -> None:
    """Reject incompatible decisions before entering conditional collectives."""
    replicas = [None] * dist.get_world_size()
    dist.all_gather_object(replicas, local)
    for rank, other in enumerate(replicas):
        if other != local:
            keys = [key for key in local if local[key] != other[key]]
            raise ValueError(f"Training replica differs from rank {rank} in {keys}")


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
    except (ValueError, RuntimeError) as error:
        error.add_note(f"Rank 0 failed during {operation}.")
        raise
    finally:
        if synchronize_failure is not None:
            failed = synchronize_failure(not completed)
            if failed and completed:
                raise RuntimeError(
                    f"Rank 0 failed during {operation}; see rank-0 logs."
                )


def broadcast_model_stat(model: torch.nn.Module) -> None:
    """Broadcast the calibrated parameters and buffers from the chief."""
    for parameter in model.parameters():
        dist.broadcast(parameter.data, src=0)
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)


def active_contact_clamps(module: torch.nn.Module) -> list[ContactClamp]:
    """Return the distinct contact clamps that observe training batches."""
    return [m for m in module.modules() if isinstance(m, ContactClamp) and not m.frozen]


@torch.no_grad()
def synchronize_contact_edges(clamps: list[ContactClamp]) -> None:
    """Merge the training tasks' distinct active contact records across ranks.

    The trainer binds the clamps in the same order on each rank. All ranks
    participate after every step, including ranks training a different task.
    """
    if not clamps or not (dist.is_available() and dist.is_initialized()):
        return
    flat = torch.cat([clamp.contacts.reshape(-1) for clamp in clamps])
    # Infinite entries mark unfilled slots; the all-gather carries them as is.
    world_size = dist.get_world_size()
    # The collective concatenates the inputs of the ranks into one flat output.
    gathered = flat.new_empty(world_size * flat.numel())
    dist.all_gather_single(gathered, flat)
    gathered = gathered.reshape(world_size, flat.numel())
    offset = 0
    for clamp in clamps:
        size = clamp.contacts.numel()
        records = gathered[:, offset : offset + size].reshape(-1, *clamp.contacts.shape)
        clamp.adopt(clamp.merged(records))
        offset += size


@contextmanager
def _training_process_group(
    process_group: dist.ProcessGroup | None = None,
) -> Iterator[None]:
    """Keep externally initialized process groups alive across training runs."""
    from deepmd.execution.runtime import (
        env,
    )

    if process_group is not None and process_group is not dist.group.WORLD:
        raise ValueError("Training requires the initialized default process group.")
    if env.DEVICE.type == "cuda" and torch.version.cuda is None:
        raise RuntimeError("Distributed CUDA training requires an NVIDIA CUDA build.")
    # NCCL object collectives use the current device from launch through teardown.
    with cuda_device(env.DEVICE):
        if "LOCAL_RANK" not in os.environ or (
            dist.is_available() and dist.is_initialized()
        ):
            yield
            return
        if not dist.is_available() or not dist.is_gloo_available():
            raise RuntimeError(
                "Distributed training requires PyTorch with Gloo support."
            )
        backend = "gloo"
        if env.DEVICE.type == "cuda":
            if not dist.is_nccl_available():
                raise RuntimeError(
                    f"Distributed training on {env.DEVICE} requires a PyTorch "
                    "build with the NCCL backend."
                )
            backend = "cuda:nccl,cpu:gloo"
        dist.init_process_group(backend=backend)
        try:
            yield
        finally:
            dist.destroy_process_group()


@contextmanager
def _check_launch() -> Iterator[dict[str, Any] | None]:
    """Agree on startup before any rank can enter a conditional collective."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        yield None
        return
    settings = {}
    complete = False
    try:
        yield settings
        complete = True
    finally:
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, settings if complete else None)
        if complete:
            for rank, other in enumerate(ranks):
                if other is None:
                    raise ValueError(
                        f"Rank {rank} failed to resolve its training input."
                    )
                if settings != other:
                    keys = [key for key in settings if settings[key] != other[key]]
                    raise ValueError(
                        f"Training launch differs from rank {rank} in {keys}."
                    )
