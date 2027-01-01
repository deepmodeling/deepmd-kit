# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device allocation failures shared by inference and AOTInductor export."""

from __future__ import (
    annotations,
)

import torch

CUDA_ALLOCATION_ERRORS = (
    "CUDA out of memory",
    "CUDA driver error: out of memory",
    "CUDA error: out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUSOLVER_STATUS_ALLOC_FAILED",
)


def is_cuda_oom(
    error: BaseException | None, caller_error: BaseException | None = None
) -> bool:
    """Follow explicit causes and unsuppressed contexts within the call."""
    seen: set[int] = set()
    while isinstance(error, RuntimeError) and id(error) not in seen:
        if isinstance(error, torch.cuda.OutOfMemoryError):
            return True
        message = str(error)
        if any(marker in message for marker in CUDA_ALLOCATION_ERRORS):
            return True
        seen.add(id(error))
        if error.__cause__ is not None:
            error = error.__cause__
        elif error.__suppress_context__ or error.__context__ is caller_error:
            break
        else:
            error = error.__context__
    return False
