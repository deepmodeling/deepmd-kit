# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adaptive frame batching for prediction and statistics."""

import logging
import math
import os
from collections.abc import (
    Callable,
)
from functools import (
    wraps,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.execution.runtime.cache import (
    BoundedCache,
)
from deepmd.tensors.device import (
    default_device,
)

log = logging.getLogger(__name__)


_CUDA_ALLOCATION_ERRORS = (
    "CUDA out of memory",
    "CUDA driver error: out of memory",
    "CUDA error: out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUSOLVER_STATUS_ALLOC_FAILED",
)


class OutOfMemoryError(Exception):
    """A single frame exceeds the available inference memory."""


class AutoBatchSize:
    """Grow inference batches and reuse the learned out-of-memory bound.

    Successful full batches grow geometrically when the workload permits.
    A failed request returns to a smaller verified size or backs off by
    whole frames. Each recovery probe doubles the number of full batches
    required for the next one. Short tails do not advance this schedule.

    A positive ``DP_INFER_BATCH_SIZE`` sets the initial atom budget and
    disables automatic growth. A batch always contains at least one frame.
    A recognized allocation failure reduces the batch size. If a single
    frame fails, the controller raises :class:`OutOfMemoryError`. CPU
    allocation failures can terminate the process, so CPU batches never
    grow automatically.

    Parameters
    ----------
    initial_batch_size : int, default: 1024
        Initial atom budget unless overridden by ``DP_INFER_BATCH_SIZE``.
    factor : float, default: 2.0
        Growth and backoff factor, greater than one.
    silent : bool, default: False
        Suppress batch size messages.
    device : torch.device, optional
        Evaluation device. Defaults to the runtime device.

    Attributes
    ----------
    current_batch_size : int
        Current atom budget.
    maximum_working_batch_size : int
        Largest verified atom count below the current failure bound.
    minimal_not_working_batch_size : int or float
        Smallest failed atom count, or infinity without an active bound.
    """

    def __init__(
        self,
        initial_batch_size: int = 1024,
        factor: float = 2.0,
        *,
        silent: bool = False,
        device: torch.device | None = None,
    ) -> None:
        if initial_batch_size <= 0 or not math.isfinite(factor) or factor <= 1:
            raise ValueError(
                "Batch size must be positive and growth factor finite and > 1"
            )
        self._device = device if device is not None else default_device()
        self.silent = silent
        self.factor = factor
        limit = int(os.environ.get("DP_INFER_BATCH_SIZE", 0))
        self.current_batch_size = limit if limit > 0 else initial_batch_size
        self._auto_growth = limit <= 0 and self.is_gpu_available()
        self._verified: BoundedCache[int, None] = BoundedCache()
        self.minimal_not_working_batch_size = math.inf
        self._successful_batches = 0
        self._reprobe_interval = 2
        self._backing_off = False
        if limit <= 0 and not self._auto_growth and not silent:
            log.warning(
                "You can use the environment variable DP_INFER_BATCH_SIZE to "
                "control the inference batch size (nframes * natoms). "
                "The default value is %d.",
                initial_batch_size,
            )

    @property
    def maximum_working_batch_size(self) -> int:
        """Largest successful atom count below the active failure bound."""
        return max(self._verified, default=0)

    def _backoff(self, frames: int, units: int) -> None:
        """Invalidate high-water marks that no longer fit, then retry fewer frames."""
        failed = frames * units
        self._successful_batches = 0
        self.minimal_not_working_batch_size = min(
            self.minimal_not_working_batch_size, failed
        )
        for size in tuple(self._verified):
            if size >= failed:
                del self._verified[size]
        if frames == 1:
            return
        # A change in available memory can invalidate many nearby sizes at
        # once. After the first retry, skip geometrically through that history.
        reduced = max(1, int(frames / self.factor)) * units
        ceiling = reduced if self._backing_off else failed - 1
        # Fixed budgets cannot regrow after an unusually small tail.
        floor = units if self._auto_growth else reduced
        proven = max((n for n in self._verified if floor <= n <= ceiling), default=0)
        self._set_batch_size(proven or reduced)
        self._backing_off = True

    def _target_frames(self, natoms: int) -> int:
        return max(self.current_batch_size // max(natoms, 1), 1)

    def execute(
        self,
        callable: Callable[[int, int], tuple[int, Any]],
        start_index: int,
        natoms: int,
        *,
        max_nframes: int | None = None,
    ) -> tuple[int, Any]:
        """Execute one batch, growing on success and backing off on OOM.

        Parameters
        ----------
        callable : Callable
            Accept the requested frame count and start index and return
            the number of evaluated frames and their results.
        start_index : int
            Index of the first frame to evaluate.
        natoms : int
            Number of atoms per frame. Non-positive values use frame units.
        max_nframes : int or None, optional
            Number of frames remaining in the input, when known.

        Returns
        -------
        int
            Number of frames evaluated, or zero after a recoverable OOM.
        Any
            Result from callable, or None after a recoverable OOM.

        Raises
        ------
        OutOfMemoryError
            A single frame exceeds the available memory.
        """
        if max_nframes is not None and max_nframes <= 0:
            raise ValueError("max_nframes must be positive")
        units_per_frame = max(natoms, 1)
        target = self._target_frames(natoms)
        frames = min(target, max_nframes) if max_nframes is not None else target
        try:
            n_batch, result = callable(frames, start_index)
        except (RuntimeError, OutOfMemoryError) as error:
            if not self.is_oom_error(error):
                raise
            self._backoff(frames, units_per_frame)
            if frames == 1:
                raise OutOfMemoryError(
                    f"Out of memory when batch size is 1 ({natoms} atoms): {error}"
                ) from error
            return 0, None

        if not 0 < n_batch <= frames:
            raise ValueError(f"Expected 1 to {frames} evaluated frames, got {n_batch}")
        self._backing_off = False
        size = n_batch * units_per_frame
        self._verified[size] = None
        if size >= self.minimal_not_working_batch_size:
            self.minimal_not_working_batch_size = math.inf
        elif self.minimal_not_working_batch_size == math.inf and n_batch == target:
            # A second full success confirms that pressure has subsided.
            self._reprobe_interval = 2
        if self._auto_growth and n_batch == target:
            self._grow_batch_size(units_per_frame)
        return n_batch, result

    def _grow_batch_size(self, units: int) -> None:
        """Reserve the last frame interval below a failed size for a probe."""
        current = max(self.current_batch_size, units)
        proposed = max(int(current * self.factor), (current // units + 1) * units)
        if proposed + units >= self.minimal_not_working_batch_size:
            self._successful_batches += 1
            if self._successful_batches < self._reprobe_interval:
                return
            self._reprobe_interval *= 2
            self._successful_batches = 0
        self._set_batch_size(proposed)

    def _set_batch_size(self, batch_size: int) -> None:
        old_batch_size = self.current_batch_size
        self.current_batch_size = batch_size
        if not self.silent and self.current_batch_size != old_batch_size:
            log.debug("Adjust batch size from %d to %d", old_batch_size, batch_size)

    def execute_all(
        self,
        callable: Callable,
        total_size: int,
        natoms: int,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Evaluate all frames in order and concatenate each output.

        Positional and keyword array arguments with two or more dimensions
        are sliced along the first axis. Scalars and one-dimensional arrays
        are shared across batches.

        Parameters
        ----------
        callable : Callable
            Evaluate a batch and return an array, a tuple of arrays or a
            dictionary of arrays, each with a leading frame axis.
        total_size : int
            Number of frames to evaluate.
        natoms : int
            Number of atoms per frame. Non-positive values use frame units.
        *args, **kwargs
            Arguments to the batch evaluator.

        Returns
        -------
        Any
            Outputs concatenated in frame order. A single-element tuple
            is unwrapped.
        """

        def execute_with_batch_size(
            batch_size: int, start_index: int
        ) -> tuple[int, Any]:
            end_index = start_index + batch_size

            def select(value: Any) -> Any:
                if (
                    getattr(value, "ndim", 0) > 1
                    and array_api_compat.is_array_api_obj(value)
                    and (start_index or value.shape[0] != batch_size)
                ):
                    return value[start_index:end_index, ...]
                return value

            return batch_size, callable(
                *(select(value) for value in args),
                **{key: select(value) for key, value in kwargs.items()},
            )

        index = 0
        results: list[Any] = []
        while index < total_size:
            n_batch, result = self.execute(
                execute_with_batch_size,
                index,
                natoms,
                max_nframes=total_size - index,
            )
            if n_batch:
                results.append(result)
                index += n_batch
        if not results:
            raise ValueError("At least one frame is required for evaluation.")

        def concatenate(values: tuple[Any, ...]) -> Any:
            first = values[0]
            if not array_api_compat.is_array_api_obj(first):
                raise RuntimeError(f"Unexpected result type {type(first)}")
            return array_api_compat.array_namespace(first).concat(values, axis=0)

        if len(results) == 1:
            output = results[0]
        elif isinstance(results[0], dict):
            return {
                key: concatenate(tuple(batch[key] for batch in results))
                for key in results[0]
            }
        elif isinstance(results[0], tuple):
            output = tuple(concatenate(column) for column in zip(*results, strict=True))
        else:
            return concatenate(tuple(results))
        return output[0] if isinstance(output, tuple) and len(output) == 1 else output

    def is_gpu_available(self) -> bool:
        """Whether this evaluator can grow batches on a CUDA device."""
        return self._device.type == "cuda"

    def is_oom_error(self, error: Exception) -> bool:
        """Recover only allocation failures explicitly attributed to the batch.

        Implicit exception contexts can come from either a caller or a
        cleanup failure. Retrying in either case can hide the primary error.
        """
        seen: set[int] = set()
        cause: BaseException | None = error
        while isinstance(cause, RuntimeError) and id(cause) not in seen:
            if isinstance(cause, torch.OutOfMemoryError) or any(
                marker in str(cause) for marker in _CUDA_ALLOCATION_ERRORS
            ):
                if self.is_gpu_available():
                    torch.cuda.empty_cache()
                return True
            seen.add(id(cause))
            cause = cause.__cause__
        return False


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
