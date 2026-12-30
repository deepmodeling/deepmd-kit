# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
import math
import os
import sys
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
from typing_extensions import (
    Self,
)

from deepmd.execution.runtime.cache import (
    BoundedCache,
)

log = logging.getLogger(__name__)


class OutOfMemoryError(Exception):
    """A single frame exceeds the available inference memory."""


class RetrySignal(Exception):
    """Signal to retry execution after OOM error."""


class AutoBatchSize:
    """Grow inference batches and reuse the learned out-of-memory bound.

    Successful full batches grow geometrically when the workload permits.
    A failed request returns to a smaller verified size or backs off by
    whole frames. Each recovery probe doubles the number of full batches
    required for the next one. Short tails do not advance this schedule.

    Notes
    -----
    In some CPU environments, the program may be directly killed when OOM. In
    this case, by default the batch size will not be increased for CPUs. The
    environment variable `DP_INFER_BATCH_SIZE` can be set as the batch size.

    In other cases, we assume all OOM error will raise :class:`OutOfMemoryError`.

    Parameters
    ----------
    initial_batch_size : int, default: 1024
        initial batch size (number of total atoms) when DP_INFER_BATCH_SIZE
        is not set
    factor : float, default: 2.
        increased factor
    silent : bool, default: False
        whether to suppress auto batch size informational logs

    Attributes
    ----------
    current_batch_size : int
        current batch size (number of total atoms)
    maximum_working_batch_size : int
        maximum working batch size
    minimal_not_working_batch_size : int or float
        minimal not working batch size
    """

    def __init__(
        self,
        initial_batch_size: int = 1024,
        factor: float = 2.0,
        *,
        silent: bool = False,
    ) -> None:
        if initial_batch_size <= 0 or not math.isfinite(factor) or factor <= 1:
            raise ValueError(
                "Batch size must be positive and growth factor finite and > 1"
            )
        self.silent = silent
        self.factor = factor
        self.oom_retry_mode = False
        limit = int(os.environ.get("DP_INFER_BATCH_SIZE", 0))
        self.current_batch_size = limit if limit > 0 else initial_batch_size
        self._auto_growth = limit <= 0 and self.is_gpu_available()
        self._verified: BoundedCache[int, None] = BoundedCache()
        self.minimal_not_working_batch_size = math.inf
        self._successful_batches = 0
        self._reprobe_interval = 2
        self._backing_off = False
        self._deferred_probe: int | None = None
        self._workspace_fraction = 0.0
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
        self._deferred_probe = None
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

    def needs_workspace_estimate(self, nframes: int, natoms: int) -> bool:
        """Only a full batch with automatic growth can use a workspace hint."""
        return self._auto_growth and nframes >= self._target_frames(natoms)

    def observe_workspace(self, fraction: float) -> None:
        """Record the largest fraction of the device budget used by this batch."""
        self._workspace_fraction = max(self._workspace_fraction, fraction)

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
            The method should accept the batch size and start_index as parameters,
            and returns executed batch size and data.
        start_index : int
            start index
        natoms : int
            Number of atoms per frame; non-positive values use frame units.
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
            OOM when batch size is 1
        """
        if max_nframes is not None and max_nframes <= 0:
            raise ValueError("max_nframes must be positive")
        units_per_frame = max(natoms, 1)
        target = self._target_frames(natoms)
        frames = min(target, max_nframes) if max_nframes is not None else target
        self._workspace_fraction = 0.0
        # Python implicitly chains callback failures to the exception being
        # handled by the caller, even when it is unrelated to this batch.
        caller_error = sys.exc_info()[1]
        try:
            n_batch, result = callable(frames, start_index)
        except (RuntimeError, OutOfMemoryError) as error:
            if not self._is_batch_oom(error, caller_error):
                raise
            self._backoff(frames, units_per_frame)
            if frames == 1:
                raise OutOfMemoryError(
                    f"Out of memory when batch size is 1 ({natoms} atoms): {error}"
                ) from error
            if self.oom_retry_mode:
                raise RetrySignal from error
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
        # The next allocation can coexist with this batch's cached block.
        # Round to whole frames before projecting its workspace requirement.
        self._deferred_probe = None
        growth = (proposed // units) / (current // units)
        if (1 + growth) * self._workspace_fraction > 1:
            return
        if proposed + units >= self.minimal_not_working_batch_size:
            self._successful_batches += 1
            if self._successful_batches < self._reprobe_interval:
                return
            if self.oom_retry_mode:
                self._deferred_probe = proposed
                return
            self._probe(proposed)
        else:
            self._set_batch_size(proposed)

    def _probe(self, proposed: int) -> None:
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
        """Execute a method with all given data.

        This method is compatible with Array API.

        Parameters
        ----------
        callable : Callable
            The method should accept *args and **kwargs as input and return the similar array.
        total_size : int
            Total size
        natoms : int
            The number of atoms
        *args
            Variable length argument list.
        **kwargs
            If 2D np.ndarray, assume the first axis is batch; otherwise do nothing.
        """

        def execute_with_batch_size(
            batch_size: int, start_index: int
        ) -> tuple[int, Any]:
            end_index = start_index + batch_size

            def select(value: Any) -> Any:
                if array_api_compat.is_array_api_obj(value) and value.ndim > 1:
                    return value[start_index:end_index, ...]
                return value

            return batch_size, callable(
                *(select(value) for value in args),
                **{key: select(value) for key, value in kwargs.items()},
            )

        self._deferred_probe = None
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
            if len(values) == 1:
                return first
            if not array_api_compat.is_array_api_obj(first):
                raise RuntimeError(f"Unexpected result type {type(first)}")
            return array_api_compat.array_namespace(first).concat(values, axis=0)

        if isinstance(results[0], dict):
            r = {
                key: concatenate(tuple(batch[key] for batch in results))
                for key in results[0]
            }
        elif isinstance(results[0], tuple):
            columns = tuple(
                concatenate(column) for column in zip(*results, strict=True)
            )
            r = columns[0] if len(columns) == 1 else columns
        else:
            r = concatenate(tuple(results))
        # Retry-mode callers discard all hook outputs on OOM and restart this
        # entire input. Probing a known failure mid-pass could restart forever.
        # Defer that probe until the pass is complete, for the next invocation.
        if self._deferred_probe is not None:
            self._probe(self._deferred_probe)
        return r

    @classmethod
    def from_option(cls, option: bool | int | Self, **kwargs: Any) -> Self | None:
        """Bind a batch budget to an evaluator or reuse an explicit controller."""
        if isinstance(option, bool):
            return cls(**kwargs) if option else None
        if isinstance(option, int):
            return cls(option, **kwargs)
        if isinstance(option, cls):
            return option
        raise TypeError("auto_batch_size should be bool, int, or AutoBatchSize")

    def is_gpu_available(self) -> bool:
        """Host execution uses a bounded frame budget."""
        return False

    def is_oom_error(self, e: Exception) -> bool:
        """Host allocations have no recoverable device exhaustion signal."""
        return False

    def _is_batch_oom(
        self, error: Exception, caller_error: BaseException | None
    ) -> bool:
        """Classify the batch failure without following the caller's context."""
        return self.is_oom_error(error)

    def set_oom_retry_mode(self, enable: bool) -> None:
        """Set OOM retry mode.

        In OOM retry mode, an OOM during execution may reduce the current
        batch size and raise :class:`RetrySignal` to indicate that execution
        should be retried.

        Callers that want all data to be re-executed must catch
        :class:`RetrySignal` and restart the full evaluation themselves.
        Recovery probes beyond a known failed size are deferred until
        :meth:`execute_all` has assembled its complete result, for the next
        invocation. Direct :meth:`execute` calls have no completion boundary
        and therefore do not schedule those probes in retry mode.

        Parameters
        ----------
        enable : bool
            True to enable OOM retry mode
        """
        self.oom_retry_mode = enable
