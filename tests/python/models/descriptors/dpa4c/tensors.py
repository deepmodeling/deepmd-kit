# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-local cluster and nonzero message-passing weights for DPA4C."""

from typing import (
    Any,
)

import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.runtime import (
    env,
)

from .support import (
    ATYPE,
    CONFIG,
    COORD,
)

# With this edge in Å, the five-atom cluster has four frozen bonds, four
# bonds in the transition zone and two beyond the contact edge.
CLAMP_EDGE = 1.8
CLAMP = {"contact_clamp": 0.75, "type_map": ["O", "H"]}


def tensor_cluster() -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the coordinates and types to the selected device."""
    return torch.tensor(COORD, device=env.DEVICE), torch.tensor(
        ATYPE, device=env.DEVICE
    )


def tensor_descriptor(**structure: Any) -> DescrptDPA4C:
    """Build a double-precision descriptor unless a test requests mixed precision."""
    descriptor = DescrptDPA4C(**{**CONFIG, "channels": 16, **structure}).to(env.DEVICE)
    if descriptor.contact_clamp is not None:
        descriptor.contact_clamp.edges.fill_(CLAMP_EDGE)
    # Zero output maps would turn the message-passing blocks into identities.
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for block in descriptor.attentions:
            for weight in block.parameters():
                if not torch.any(weight):
                    values = torch.randn(
                        weight.shape, generator=generator, dtype=weight.dtype
                    )
                    weight.copy_(values)
    return descriptor
