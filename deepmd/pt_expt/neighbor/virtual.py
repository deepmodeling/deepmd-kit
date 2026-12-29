# SPDX-License-Identifier: LGPL-3.0-or-later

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
