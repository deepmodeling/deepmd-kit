# SPDX-License-Identifier: LGPL-3.0-or-later
"""Precision maps and the lazily resolved PyTorch execution device."""

import torch

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    precision_maps,
)
from deepmd.execution.runtime.threads import (
    configure_threads,
)
from deepmd.tensors.device import (
    default_device,
)

configure_threads()

DEVICE: torch.device


def __getattr__(name: str) -> torch.device:
    """Bind the process default only when a caller requests it."""
    if name != "DEVICE":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global DEVICE
    DEVICE = default_device()
    return DEVICE


PRECISION_DICT, RESERVED_PRECISION_DICT = precision_maps(torch)
GLOBAL_PT_FLOAT_PRECISION = PRECISION_DICT["default"]
GLOBAL_PT_ENER_FLOAT_PRECISION = PRECISION_DICT[GLOBAL_ENER_FLOAT_PRECISION.__name__]

__all__ = [
    "DEFAULT_PRECISION",
    "DEVICE",
    "GLOBAL_ENER_FLOAT_PRECISION",
    "GLOBAL_NP_FLOAT_PRECISION",
    "GLOBAL_PT_ENER_FLOAT_PRECISION",
    "GLOBAL_PT_FLOAT_PRECISION",
    "PRECISION_DICT",
    "RESERVED_PRECISION_DICT",
]
