# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer typed arrays to model and execution devices."""

from typing import (
    overload,
)

import ml_dtypes
import numpy as np
import torch

from deepmd.dpmodel.precision import PRECISION_DICT as NP_PRECISION_DICT
from deepmd.execution.runtime import (
    env,
)

_NUMPY_TO_TORCH = {
    dtype: env.PRECISION_DICT[key]
    for key, dtype in NP_PRECISION_DICT.items()
    if key in env.PRECISION_DICT
}


@overload
def to_torch_tensor(
    xx: np.ndarray, *, device: torch.device | None = None
) -> torch.Tensor: ...


@overload
def to_torch_tensor(xx: None, *, device: torch.device | None = None) -> None: ...


def to_torch_tensor(
    xx: np.ndarray | None,
    *,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    """Copy arrays into independently owned tensors with the declared precision."""
    if xx is None:
        return None
    if not isinstance(xx, np.ndarray):
        return xx
    prec = _NUMPY_TO_TORCH.get(xx.dtype.type)
    if prec is None:
        raise ValueError(f"unknown precision {xx.dtype}")
    if xx.dtype == ml_dtypes.bfloat16:
        # https://github.com/pytorch/pytorch/issues/109873
        xx = xx.astype(np.float32)
    return torch.tensor(
        xx, dtype=prec, device=device if device is not None else env.DEVICE
    )
