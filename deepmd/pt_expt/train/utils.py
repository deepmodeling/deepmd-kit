# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training utility functions."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.train.inference import (
    infer_compile_enabled as infer_compile_enabled,
)
from deepmd.dpmodel.train.inference import infer_env_defaults as infer_env_defaults
from deepmd.dpmodel.train.inference import scoped_env_defaults as scoped_env_defaults

if TYPE_CHECKING:
    import torch


def count_parameters(module: torch.nn.Module) -> tuple[int, int]:
    """
    Count the parameters of a module.

    Parameters
    ----------
    module : torch.nn.Module
        The module to inspect.

    Returns
    -------
    tuple[int, int]
        The number of trainable parameters and the total number of parameters.
    """
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total
