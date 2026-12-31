# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch memory recovery and batching for inference and statistics."""

from collections.abc import (
    Callable,
)
from functools import (
    wraps,
)

import numpy as np
import torch

from deepmd.batch_size import AutoBatchSize as AutoBatchSizeBase
from deepmd.execution.runtime import (
    env,
)

_CUDA_ALLOCATION_ERRORS = (
    "CUDA out of memory",
    "CUDA driver error: out of memory",
    "CUDA error: out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUSOLVER_STATUS_ALLOC_FAILED",
)


def _is_allocation_failure(
    error: BaseException | None, caller_error: BaseException | None = None
) -> bool:
    """Follow explicit causes and unsuppressed contexts within the call."""
    seen: set[int] = set()
    while isinstance(error, RuntimeError) and id(error) not in seen:
        if isinstance(error, torch.OutOfMemoryError):
            return True
        message = str(error)
        if any(marker in message for marker in _CUDA_ALLOCATION_ERRORS):
            return True
        seen.add(id(error))
        if error.__cause__ is not None:
            error = error.__cause__
        elif error.__suppress_context__ or error.__context__ is caller_error:
            break
        else:
            error = error.__context__
    return False


class AutoBatchSize(AutoBatchSizeBase):
    """Adapt inference batches to recoverable allocation failures.

    Parameters
    ----------
    initial_batch_size : int, default: 1024
        Initial atom budget unless overridden by ``DP_INFER_BATCH_SIZE``.
    factor : float, default: 2.0
        Growth and backoff factor, greater than one.
    silent : bool, optional
        Suppress batch size logging.
    device : torch.device, optional
        Evaluation device. A frozen artifact can select a device independently
        of the process default. CPU batches stay bounded even on CUDA hosts.

    Notes
    -----
    The shared controller grows successful batches and remembers OOM bounds.
    Successful inference neither profiles the CUDA allocator nor clears its
    cache. CUDA-specific behavior is limited to recognizing and recovering
    from out-of-memory errors.
    """

    def __init__(
        self,
        initial_batch_size: int = 1024,
        factor: float = 2.0,
        *,
        silent: bool = False,
        device: torch.device | None = None,
    ) -> None:
        self._device = device
        super().__init__(initial_batch_size, factor, silent=silent)

    def is_gpu_available(self) -> bool:
        """Check whether evaluation runs on CUDA."""
        device = self._device if self._device is not None else env.DEVICE
        return device.type == "cuda"

    def is_oom_error(
        self, error: Exception, caller_error: BaseException | None = None
    ) -> bool:
        """Retry allocation failures and release cached memory for CUDA batches."""
        if not _is_allocation_failure(error, caller_error):
            return False
        if self.is_gpu_available():
            torch.cuda.empty_cache()
        return True


def batch_stat_forward(forward: Callable, device: torch.device) -> Callable:
    """Predict output statistics in bounded, gradient-free inference batches.

    The controller uses ``DP_INFER_BATCH_SIZE`` as an initial atom budget
    and always evaluates at least one frame. It retries recoverable
    allocation failures with smaller batches and preserves frame order
    so that predictions remain aligned with labels.

    Parameters
    ----------
    forward
        A forward of the atomic model, taking per-frame ``coord`` and
        ``atype`` with shape (nframes, ...) and arrays of batch-leading shape
        after them, and returning a dict of batch-leading arrays.
    device
        Device holding the model's output statistics.

    Returns
    -------
    Callable
        The same call, evaluated batch by batch.
    """
    batch_size = AutoBatchSize(device=device)

    @wraps(forward)
    @torch.no_grad()
    def batched(
        coord: np.ndarray,
        atype: np.ndarray,
        box: np.ndarray | None,
        **kwargs: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        return batch_size.execute_all(
            forward, atype.shape[0], atype.shape[1], coord, atype, box, **kwargs
        )

    return batched
