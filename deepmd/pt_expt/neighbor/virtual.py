# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import (
    NamedTuple,
)

import torch


def concat_switch_virtual(
    extended_tensor: torch.Tensor,
    extended_tensor_virtual: torch.Tensor,
    nloc: int,
) -> torch.Tensor:
    """
    Concat real and virtual extended tensors, and switch all the local ones to the first nloc * 2 atoms.
    - [:, :nloc]: original nloc real atoms.
    - [:, nloc: nloc + nloc]: virtual atoms corresponding to nloc real atoms.
    - [:, nloc + nloc: nloc + nall]: ghost real atoms.
    - [:, nloc + nall: nall + nall]: virtual atoms corresponding to ghost real atoms.
    """
    # The two parts partition the extended axis exactly, including zero ghosts.
    # Explicit sizes keep Inductor from independently estimating clamped slices.
    sizes = [nloc, extended_tensor.shape[1] - nloc]
    local, ghost = extended_tensor.split(sizes, dim=1)
    virtual_local, virtual_ghost = extended_tensor_virtual.split(sizes, dim=1)
    return torch.cat((local, virtual_local, ghost, virtual_ghost), dim=1)


def split_virtual(tensor: torch.Tensor, nloc: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Restore real and virtual outputs in their original local-then-ghost order."""
    nghost = tensor.shape[1] // 2 - nloc
    local, virtual_local, ghost, virtual_ghost = tensor.split(
        [nloc, nloc, nghost, nghost], dim=1
    )
    return torch.cat((local, ghost), dim=1), torch.cat(
        (virtual_local, virtual_ghost), dim=1
    )


class SiteIndex(NamedTuple):
    """Bidirectional indices for paired sites on a flat physical atom axis."""

    real: torch.Tensor
    virtual: torch.Tensor
    owner: torch.Tensor
    is_virtual: torch.Tensor

    def pack(self, real: torch.Tensor, virtual: torch.Tensor) -> torch.Tensor:
        """Gather two physical fields in frame-major site order."""
        rows = torch.where(self.is_virtual, self.owner + real.shape[0], self.owner)
        return torch.cat((real, virtual)).index_select(0, rows)


def site_indices(
    n_node: torch.Tensor,
    n_local: torch.Tensor | None,
    count: int,
) -> SiteIndex:
    """Map physical rows and site rows without reading frame sizes on the host.

    Each frame stores its local atoms before its ghosts. Each of these
    blocks expands to all real sites followed by their virtual partners.
    A padding suffix beyond the per-frame counts forms a separate block.
    """
    sizes = n_node
    if n_local is not None:
        sizes = torch.stack((n_local, n_node - n_local), dim=1).flatten()
    ends = sizes.cumsum(0)
    atom = torch.arange(count, dtype=torch.int64, device=n_node.device)
    block = torch.searchsorted(ends, atom, right=True)
    bounds = torch.cat((ends.new_zeros(1), ends, ends.new_full((1,), count)))
    start = bounds[block]
    width = bounds[block + 1] - start
    real = start + atom
    # Site j belongs to the same block as physical row floor(j / 2).
    # Both halves of the site block have the same sequence of owners.
    site = torch.arange(2 * count, dtype=torch.int64, device=n_node.device)
    half = site // 2
    first = start[half]
    length = width[half]
    is_virtual = site >= 2 * first + length
    owner = site - first - torch.where(is_virtual, length, 0)
    return SiteIndex(real, real + width, owner, is_virtual)
