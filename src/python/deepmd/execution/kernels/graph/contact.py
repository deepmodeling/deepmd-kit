# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device kernels for recording contact distances.

Training batches update the persistent contact record and edge buffers
in place so compiled evaluation graphs see each update. Distributed training
merges the records across ranks.
"""

from functools import (
    cache,
)

import torch

from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    CONTACT_BIN_SCALE,
    ContactClamp,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)


@cache
def _has_contact_kernel(name: str) -> bool:
    """Check the registered CUDA implementation for a contact record overload."""
    from deepmd.execution.kernels.matching.registration import (
        has_op,
    )

    return has_op(name, "cuda", allow_composite=False)


def _use_cuda_record(clamp: ContactClamp, data: torch.Tensor, name: str) -> bool:
    return (
        isinstance(data, torch.Tensor)
        and is_nvidia(data.device)
        and data.dtype in (torch.float32, torch.float64)
        and clamp.contacts.dtype == clamp.start.dtype == torch.float64
        and _has_contact_kernel(name)
    )


def record_edges(
    clamp: ContactClamp,
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    atype: torch.Tensor,
    edge_mask: torch.Tensor,
    node_frame: torch.Tensor,
    nframes: int | None,
) -> torch.Tensor | None:
    """Read both types, the frame and the distance in the minima pass."""
    if (
        not _use_cuda_record(clamp, edge_vec, "contact_record.graph")
        or not edge_vec.is_contiguous()
    ):
        return None
    return torch.ops.deepmd.contact_record.graph(
        edge_vec,
        edge_index.long().contiguous(),
        atype.long().contiguous(),
        edge_mask.bool().contiguous(),
        node_frame.long().contiguous(),
        clamp.start,
        clamp.contacts,
        CONTACT_BIN_SCALE,
        nframes,
    )


def record_contacts(
    clamp: ContactClamp,
    distance: torch.Tensor,
    center_type: torch.Tensor,
    neighbor_type: torch.Tensor,
    mask: torch.Tensor,
    frame: torch.Tensor,
) -> torch.Tensor | None:
    """Reduce per-frame minima into the cumulative contact record."""
    if not _use_cuda_record(clamp, distance, "contact_record"):
        return None
    return torch.ops.deepmd.contact_record(
        distance.contiguous(),
        center_type.long().contiguous(),
        neighbor_type.long().contiguous(),
        mask.bool().contiguous(),
        frame.long().contiguous(),
        clamp.start,
        clamp.contacts,
        CONTACT_BIN_SCALE,
    )
