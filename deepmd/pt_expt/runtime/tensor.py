# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conversion of training arrays to PyTorch tensors."""

from typing import (
    overload,
)

import ml_dtypes
import numpy as np
import torch

from deepmd.dpmodel.common import PRECISION_DICT as NP_PRECISION_DICT
from deepmd.pt_expt.runtime import (
    env,
)

_NUMPY_TO_TORCH = {
    dtype: env.PRECISION_DICT[key]
    for key, dtype in NP_PRECISION_DICT.items()
    if key in env.PRECISION_DICT
}


@overload
def to_torch_tensor(xx: np.ndarray) -> torch.Tensor: ...


@overload
def to_torch_tensor(xx: None) -> None: ...


def to_torch_tensor(
    xx: np.ndarray | None,
) -> torch.Tensor | None:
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
    return torch.tensor(xx, dtype=prec, device=env.DEVICE)
