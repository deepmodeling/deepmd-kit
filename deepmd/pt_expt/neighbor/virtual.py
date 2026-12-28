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
    # The real sites define the output precision, even for higher-precision spin scales.
    extended_tensor_virtual = extended_tensor_virtual.to(dtype=extended_tensor.dtype)
    return torch.cat(
        [
            extended_tensor[:, :nloc],
            extended_tensor_virtual[:, :nloc],
            extended_tensor[:, nloc:],
            extended_tensor_virtual[:, nloc:],
        ],
        dim=1,
    )
