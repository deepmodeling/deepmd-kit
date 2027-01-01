# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint assembly for replicated parameters with sharded optimizer state."""

from __future__ import (
    annotations,
)

import io
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist
from torch.utils._pytree import (
    tree_map_only,
)

from deepmd.config.training import (
    validate_zero_stage,
)

from .hybrid_muon import (
    HybridMuonOptimizer,
)
from .optimizer_state import (
    load_local_state,
)

if TYPE_CHECKING:
    from torch.distributed.optim import (
        ZeroRedundancyOptimizer,
    )


# Each rank allocates at most 64 MiB for its transfer buffer. The writer
# also accumulates each incoming archive until it can be deserialized.
_RECEIVE_BYTES = 64 << 20


def optimizer_sharding(training: dict[str, Any], world_size: int) -> bool:
    """Resolve whether the optimizer state is partitioned across ranks."""
    stage = training.get("zero_stage", 0)
    validate_zero_stage(stage)
    if stage == 0 or world_size == 1:
        return False
    if training.get("change_bias_after_training"):
        raise ValueError(
            "Set training.change_bias_after_training to false when sharding "
            "optimizer state with training.zero_stage=1."
        )
    return True


def _gather_shards(
    state: dict[int, Any], group: dist.ProcessGroup, device: torch.device
) -> dict[int, Any]:
    """Route variable-length CPU archives only to the checkpoint writer."""
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    archive = io.BytesIO()
    if rank and state:
        torch.save(state, archive)
    size = archive.tell()
    data = (
        torch.frombuffer(archive.getbuffer(), dtype=torch.uint8)
        if size
        else torch.empty(0, dtype=torch.uint8, device="cpu")
    )
    sizes = torch.empty(world, device=device, dtype=torch.int64)
    dist.all_gather(list(sizes.split(1)), sizes.new_tensor([size]), group=group)
    remaining = sizes.tolist()
    streams = (
        {i: io.BytesIO() for i, n in enumerate(remaining) if n} if rank == 0 else {}
    )
    # Each rank either sends or receives. A single allocation suffices
    # even when the number of active senders changes between rounds.
    capacity = min(_RECEIVE_BYTES, size if rank else sum(remaining))
    staging = torch.empty(capacity, dtype=torch.uint8, device=device)
    offset = 0
    while any(remaining):
        # Empty destinations have zero splits. Every rank follows the same
        # schedule, including ranks whose entire shard has already been sent.
        limit = _RECEIVE_BYTES // sum(length > 0 for length in remaining)
        counts = [min(length, limit) for length in remaining]
        length = counts[rank]
        send = staging[:length]
        if length:
            send.copy_(data[offset : offset + length], non_blocking=True)
        recv = staging[: 0 if rank else sum(counts)]
        dist.all_to_all_single(
            recv,
            send,
            output_split_sizes=counts if rank == 0 else [0] * world,
            input_split_sizes=[length] + [0] * (world - 1),
            group=group,
        )
        offset += length
        remaining = [n - c for n, c in zip(remaining, counts, strict=True)]
        if rank:
            continue
        for i, chunk in enumerate(recv.cpu().split(counts)):
            if not counts[i]:
                continue
            stream = streams[i]
            stream.write(chunk.numpy())
            if remaining[i]:
                continue
            stream.seek(0)
            state.update(torch.load(stream, map_location="cpu", weights_only=True))
            stream.close()
    return {} if rank else dict(sorted(state.items()))


def _parameter_indices(
    optimizer: ZeroRedundancyOptimizer, groups: list[dict[str, Any]]
) -> dict[torch.Tensor, int]:
    """Map live parameters to their global slot numbers across rank partitions."""
    return {
        p: index
        for live, saved in zip(optimizer.param_groups, groups, strict=True)
        for p, index in zip(live["params"], saved["params"], strict=True)
    }


def load_optimizer_state(
    optimizer: ZeroRedundancyOptimizer, checkpoint: dict[str, Any]
) -> None:
    """Restore the local partition using the underlying optimizer's device policy.

    Adam step counters reside on the parameter device for fused updates.
    Scalar moments and per-parameter clocks also follow their owning tensor.
    """
    groups = checkpoint["param_groups"]
    indices = _parameter_indices(optimizer, groups)
    local = optimizer.optim
    local_groups = [
        dict(saved, params=[indices[p] for p in live["params"]])
        for live, saved in zip(local.param_groups, groups, strict=True)
    ]
    state = checkpoint["state"]
    load_local_state(
        local,
        {
            "param_groups": local_groups,
            "state": {
                i: state[i]
                for group in local_groups
                for i in group["params"]
                if i in state
            },
        },
    )
    for exposed, restored in zip(
        optimizer.param_groups, local.param_groups, strict=True
    ):
        params = exposed["params"]
        exposed.clear()
        exposed.update(restored, params=params)


def collect_optimizer_state(optimizer: ZeroRedundancyOptimizer) -> dict[str, Any]:
    """Collect the live local state under the global optimizer parameter IDs."""
    group = optimizer.process_group
    # The base serializer supplies the public parameter ordering and all
    # group options, including scheduler and optimizer-specific scalars.
    groups = torch.optim.Optimizer.state_dict(optimizer)["param_groups"]
    indices = _parameter_indices(optimizer, groups)
    local = optimizer.optim
    state = {indices[p]: value for p, value in local.state.items()}
    device = next(iter(indices)).device
    cpu, groups = tree_map_only(
        torch.Tensor, lambda t: t.detach().to("cpu", non_blocking=True), (state, groups)
    )
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    if dist.get_backend(group) == "gloo":
        device = torch.device("cpu")
    if isinstance(local, HybridMuonOptimizer):
        local.attach_shard_clocks(cpu, groups)
    full = _gather_shards(cpu, group, device)
    if dist.get_rank(group) != 0:
        return {}
    if isinstance(local, HybridMuonOptimizer):
        local.merge_shard_clocks(full, groups)
    return {"state": full, "param_groups": groups}
