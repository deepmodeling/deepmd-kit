# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    DPA4Functions,
)
from deepmd.execution.kernels.dpa4 import (
    selection,
)


def selected(module: torch.nn.Module) -> DPA4Functions:
    """Bind a live test module after loading and device placement."""
    return selection.select_functions(module, device=next(module.parameters()).device)


def kernel_descriptor(
    ntypes: int,
    sel: list[int],
    rcut: float,
    precision: str = "float32",
    **overrides: Any,
) -> DescrptDPA4:
    """Build a small DPA4 descriptor in the deployed layout."""
    options = {
        "ntypes": ntypes,
        "sel": sel,
        "rcut": rcut,
        "channels": 32,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "mixing_layers": 3,
        "radial_so2_mode": "degree_channel",
        "radial_so2_rank": 1,
        "n_atten_head": 1,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": precision,
        "seed": 7,
    }
    descriptor = DescrptDPA4(**{**options, **overrides})
    return descriptor
