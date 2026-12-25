# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometry shared by packed neighbor searches."""

import torch


def packed_counts(
    coord: torch.Tensor, atype: torch.Tensor, n_node: torch.Tensor
) -> tuple[torch.Tensor, list[int]]:
    """Validate packed frames and return device counts and host split sizes."""
    if n_node.ndim != 1 or n_node.dtype not in (torch.int32, torch.int64):
        raise ValueError("n_node must be a vector of integer counts")
    sizes = n_node.tolist()
    if (
        any(n < 0 for n in sizes)
        or coord.shape != (sum(sizes), 3)
        or atype.shape != (coord.shape[0],)
    ):
        raise ValueError("packed coord and atype must match n_node")
    return n_node.to(device=coord.device, dtype=torch.int64), sizes


def pad_coordinates(
    coord: torch.Tensor, n_node: torch.Tensor, frame: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rectangular coordinates and the flat slot of each packed atom."""
    nf = n_node.shape[0]
    offset = torch.cumsum(n_node, 0) - n_node
    # The node total is the leading axis of the flat coordinates, so it is read
    # from the shape rather than from ``n_node.sum()``: summing on the device
    # and reading the result back synchronizes the stream once per step.
    slot = (
        torch.arange(coord.shape[0], dtype=n_node.dtype, device=n_node.device)
        - offset[frame]
    )
    padded_index = frame * width + slot

    padded_coord = coord.new_zeros((nf * width, 3))
    padded_coord.index_copy_(0, padded_index.long(), coord)
    return padded_coord.view(nf, width, 3), padded_index
