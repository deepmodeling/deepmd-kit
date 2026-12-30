# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import (
    Callable,
)
from functools import (
    wraps,
)

import numpy as np
import torch

from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.budget import AutoBatchSize as AutoBatchSizeBase
from deepmd.execution.runtime.errors import (
    is_cuda_oom,
)


class AutoBatchSize(AutoBatchSizeBase):
    """Auto batch size.

    Parameters
    ----------
    initial_batch_size : int, default: 1024
        initial batch size (number of total atoms) when DP_INFER_BATCH_SIZE
        is not set
    factor : float, default: 2.
        increased factor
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

    def is_oom_error(self, e: Exception) -> bool:
        """Retry only failures with an explicit device allocation diagnosis."""
        return self._is_batch_oom(e, None)

    def _is_batch_oom(
        self, error: Exception, caller_error: BaseException | None
    ) -> bool:
        if not is_cuda_oom(error, caller_error):
            return False
        torch.cuda.empty_cache()
        return True


def batch_stat_forward(forward: Callable) -> Callable:
    """Predict output statistics in bounded, gradient-free inference batches.

    A sampled system holds every frame its statistics use, which a large
    system cannot evaluate at once next to the neighbor lists it builds; the
    inference controller keeps the prediction within ``DP_INFER_BATCH_SIZE``
    atoms, retries a CUDA out-of-memory error with smaller batches, and keeps
    the frame order, which the pairing of predictions with labels relies on.
    The prediction carries no gradient: the statistics only read values.

    Parameters
    ----------
    forward
        A forward of the atomic model, taking per-frame ``coord`` and
        ``atype`` with shape (nframes, ...) and arrays of batch-leading shape
        after them, and returning a dict of batch-leading arrays.

    Returns
    -------
    Callable
        The same call, evaluated batch by batch.
    """
    batch_size = AutoBatchSize()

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
