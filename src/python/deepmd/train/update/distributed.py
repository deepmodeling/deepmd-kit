# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training collectives and model distribution."""

from collections.abc import (
    Callable,
)

import torch
import torch.distributed as dist

from deepmd.execution.neighbor.contact_clamp import (
    ContactClamp,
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
