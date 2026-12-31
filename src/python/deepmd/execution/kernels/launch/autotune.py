# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-device launch tables and freeze-time kernel tuning.

Triton graph kernels use shape-specific launches from level two onwards.
Compact programs tune only the fitting networks selected in their route.
Both kinds of measurements apply to the deployment GPU.
"""

from __future__ import (
    annotations,
)

import logging
from collections import (
    ChainMap,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from functools import (
    lru_cache,
    partial,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.cache import (
    BoundedCache,
)
from deepmd.execution.kernels.dispatch import (
    triton_infer_level,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.target import (
    tuning_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    from deepmd.execution.contract import (
        CanonicalRoute,
    )

log = logging.getLogger(__name__)

_Shape = tuple[int, ...]


def device_table_key(name: str, keys: Iterable[str]) -> str:
    """Match the longest whole-token prefix, or use the full name for a new GPU."""
    matches = (gpu for gpu in keys if name == gpu or name.startswith(f"{gpu} "))
    return max(matches, key=len, default=name)


def device_table[Key, Config](
    name: str, tables: dict[str, dict[Key, Config]]
) -> dict[Key, Config]:
    """Select the built-in table for a GPU."""
    return tables.get(device_table_key(name, tables), {})


class LaunchTables[Config]:
    """Keep the built-in and measured launch tables local to each CUDA device.

    The longest whole-token GPU prefix selects the built-in defaults. Runtime
    measurements override those entries, including explicit defaults.
    """

    def __init__(
        self,
        families: tuple[str, ...],
        builtins: dict[str, dict[str, dict[_Shape, Config]]],
    ) -> None:
        self.families = families
        self.builtins = builtins
        self._trials: ContextVar[
            dict[tuple[int | None, str], ChainMap[_Shape, Config]] | None
        ] = ContextVar("launch_trials", default=None)

    @lru_cache
    def _device(self, index: int | None) -> dict[str, ChainMap[_Shape, Config]]:
        name = "" if index is None else torch.cuda.get_device_name(index)
        defaults = device_table(name, self.builtins)
        return {
            family: ChainMap(BoundedCache(), defaults.get(family, {}))
            for family in self.families
        }

    def entries(
        self, family: str, device: torch.device | None = None
    ) -> ChainMap[_Shape, Config]:
        """Use a deployment target while tracing, otherwise the live tensor device."""
        index = tuning_device(device)
        trials = self._trials.get()
        if trials is not None and (index, family) in trials:
            return trials[index, family]
        return self._device(index)[family]

    @contextmanager
    def trial(
        self, family: str, key: _Shape, device: torch.device | None = None
    ) -> Iterator[Callable[[Config], None]]:
        """Temporarily override one launch without evicting measured entries.

        Each trial adds a private map above the current lookup. Resetting its
        context restores the enclosing trial or the original device tables,
        including the distinction between missing keys and explicit defaults.
        """
        overlay = self.entries(family, device).new_child()
        trials = dict(self._trials.get() or {})
        trials[tuning_device(device), family] = overlay
        token = self._trials.set(trials)
        try:
            yield partial(overlay.__setitem__, key)
        finally:
            self._trials.reset(token)


# At least one full block and a tail for every candidate edge tile.
CHECK_EDGES = 257


def block_diagonal_wigner(n_edge: int, lmax: int, device: torch.device) -> torch.Tensor:
    """Generate an fp32 block-diagonal stand-in for Wigner D with shape (E, D, D)."""
    dim = (lmax + 1) ** 2
    wigner = torch.zeros(n_edge, dim, dim, device=device, dtype=torch.float32)
    for degree in range(lmax + 1):
        lo, hi = degree**2, (degree + 1) ** 2
        wigner[:, lo:hi, lo:hi].normal_()
    return wigner


def benchmark_launch(
    run: Callable[[], object], *, iters: int = 20, warmup: int = 3
) -> float:
    """Return mean device time per launch in milliseconds on the active stream."""
    for _ in range(warmup):
        run()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        run()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iters


def best_launch(
    family: str,
    candidates: Iterable[tuple[int, ...]],
    prepare: Callable[..., Callable[[], object]],
    validate: Callable[..., bool],
    rejected: tuple[type[Exception], ...],
    *,
    iters: int = 20,
    warmup: int = 3,
    verbose: bool = True,
) -> tuple[int, ...]:
    """Time each launch and check candidates in order of increasing duration.

    The validation runs outside the timed region. A short probe can exercise
    a partial edge tile independently of the benchmark graph size.
    """
    ranked = []
    for config in candidates:
        try:
            elapsed = benchmark_launch(prepare(*config), iters=iters, warmup=warmup)
        except rejected as error:
            if verbose:
                log.debug("%s %s rejected: %s", family, config, error)
            continue
        if verbose:
            log.debug("%s %s %.3f ms", family, config, elapsed)
        ranked.append((elapsed, config))

    for elapsed, config in sorted(ranked):
        try:
            valid = validate(*config)
        except rejected as error:
            if verbose:
                log.debug("%s %s rejected: %s", family, config, error)
            continue
        if valid:
            if verbose:
                log.debug("BEST %s %s %.3f ms", family, config, elapsed)
            return config
        log.warning("%s %s failed numerical validation", family, config)
    raise RuntimeError(f"No launch configuration passed validation for {family}.")


@torch.no_grad()
def relative_peak_error(value: torch.Tensor, target: torch.Tensor) -> float:
    """Normalize the maximum absolute error by the reference peak."""
    if value.shape != target.shape:
        return float("inf")
    dtype = torch.promote_types(
        torch.float32, torch.promote_types(value.dtype, target.dtype)
    )
    reference = target.to(dtype)
    error = (value.to(dtype) - reference).abs().amax()
    return float(error / reference.abs().amax().clamp_min(1e-30))


def launch_matches(
    outputs: torch.Tensor | tuple[torch.Tensor, ...],
    reference: torch.Tensor | tuple[torch.Tensor, ...],
) -> bool:
    """Bound the peak error of each output relative to its own reference scale."""
    actual = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
    expected = (reference,) if isinstance(reference, torch.Tensor) else reference
    if len(actual) != len(expected):
        return False
    for value, target in zip(actual, expected, strict=True):
        # The training gate sums three bfloat16 products before the final
        # store. Allow for intermediate rounding against the float32 reference.
        tolerance = max(5e-6, 2 * torch.finfo(value.dtype).eps)
        if not relative_peak_error(value, target) <= tolerance:
            return False
    return True


def run_autotune(
    model: torch.nn.Module, device: torch.device, lower_kind: str | CanonicalRoute
) -> None:
    """Measure the launches used by the selected graph or compact evaluator.

    Each tuner fills missing entries for the deployment device before tracing.
    A measurement failure leaves the built-in defaults available to the trace.
    """
    if not is_nvidia(device) or not torch.cuda.is_available():
        return
    route = None if isinstance(lower_kind, str) else lower_kind
    if route is not None and route.fitting_networks:
        from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
            tune_fitting_routes,
        )

        try:
            tune_fitting_routes(model, route)
        except (ImportError, RuntimeError):
            log.warning(
                "Autotuner graph_fitting_routes failed. Keeping default launches.",
                exc_info=True,
            )
    graph = lower_kind == "graph" if route is None else route.engine is None
    level = triton_infer_level()
    if graph and level >= 2:
        from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
            TRITON_AVAILABLE,
        )

        if not TRITON_AVAILABLE:
            return
        try:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.tuning import (
                collect_model_sweep_specs,
                tune_missing_configs,
            )

            specs = collect_model_sweep_specs(model, active_only=True)
            if specs:
                tune_missing_configs(specs, level=level, device=device)
        except (ImportError, RuntimeError):
            log.warning(
                "DPA4 Triton tuning failed. Keeping default launches.", exc_info=True
            )
