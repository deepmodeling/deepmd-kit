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
from collections.abc import (
    Callable,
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
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)
from deepmd.execution.kernels.dispatch import (
    triton_infer_level,
    tuning_device,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from deepmd.execution.programs.contract import (
        CanonicalRoute,
    )

log = logging.getLogger(__name__)

# Fully fused canonical programs never execute the Triton graph kernels.
TRITON_LOWER_KINDS = ("graph",)

# Family name -> (tuner(model, level, device), lowest level, lower kinds or
# None for all). Keying by name makes repeated registration (e.g. module
# re-import) idempotent.
Autotuner = Callable[[torch.nn.Module, int, torch.device], None]
_AUTOTUNERS: dict[str, tuple[Autotuner, int, frozenset[str] | None]] = {}


_Shape = tuple[int, ...]


def device_table[Key, Config](
    name: str, tables: dict[str, dict[Key, Config]]
) -> dict[Key, Config]:
    """Select the longest GPU name prefix ending on a whole token."""
    matches = (gpu for gpu in tables if name == gpu or name.startswith(f"{gpu} "))
    return tables.get(max(matches, key=len, default=""), {})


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
    return float((value - target).abs().amax() / target.abs().amax().clamp_min(1e-30))


def launch_matches(
    outputs: torch.Tensor | tuple[torch.Tensor, ...],
    reference: torch.Tensor | tuple[torch.Tensor, ...],
) -> bool:
    """Bound the peak error of each output relative to its own reference scale."""
    actual = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
    expected = (reference,) if isinstance(reference, torch.Tensor) else reference
    for value, target in zip(actual, expected, strict=True):
        # The training gate sums three bfloat16 products before the final
        # store. Allow for intermediate rounding against the float32 reference.
        tolerance = max(5e-6, 2 * torch.finfo(value.dtype).eps)
        if not relative_peak_error(value, target) <= tolerance:
            return False
    return True


def register_autotuner(
    name: str,
    tuner: Autotuner,
    min_level: int = 2,
    lower_kinds: tuple[str, ...] | None = None,
) -> None:
    """Register a kernel family's freeze-time tuner.

    Parameters
    ----------
    name : str
        Unique family identifier; a repeated name replaces the prior tuner.
    tuner : Callable[[torch.nn.Module, int, torch.device], None]
        Measures the keys ``model`` needs for this family that are not already
        covered and registers the winners into the family's table. Receives
        the resolved ``DP_TRITON_INFER`` level and the target CUDA device.
    min_level : int, optional
        Lowest ``DP_TRITON_INFER`` level at which the tuner runs, by default 2,
        that of the Triton launch tables.
    lower_kinds : tuple[str, ...] or None, optional
        Lower kinds whose programs call the kernels of the family; a freeze
        to another lower kind skips the tuner. By default it runs for every
        lower kind.
    """
    _AUTOTUNERS[name] = (
        tuner,
        min_level,
        None if lower_kinds is None else frozenset(lower_kinds),
    )


def run_autotune(
    model: torch.nn.Module, device: torch.device, lower_kind: str | CanonicalRoute
) -> None:
    """Tune every registered kernel family for ``model`` on ``device``.

    Called by a freeze path after the model is built and before it is traced,
    so the lookups made while tracing return freshly tuned choices. A no-op
    off CUDA; each tuner runs from the level it registered with, for the lower
    kinds it registered with.

    Parameters
    ----------
    model : torch.nn.Module
        The model about to be frozen; tuners walk it for their shape keys.
    device : torch.device
        The target CUDA device the artifact will run on.
    lower_kind : str or CanonicalRoute
        Ordinary lower kind or the compact evaluator selected for this snapshot.
    """
    if not is_nvidia(device) or not torch.cuda.is_available():
        return
    level = triton_infer_level()
    route = None if isinstance(lower_kind, str) else lower_kind
    if route is not None:
        lower_kind = "graph" if route.engine is None else CANONICAL_LOWER_KIND
    tuners = {
        name: tuner
        for name, (tuner, min_level, kinds) in _AUTOTUNERS.items()
        if level >= min_level and (kinds is None or lower_kind in kinds)
    }
    if route is not None and route.fitting_networks:
        from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
            tune_fitting_routes,
        )

        tuners["graph_fitting_routes"] = partial(tune_fitting_routes, route=route)
    for name, tuner in tuners.items():
        # A tuning failure must degrade to the built-in / default tables rather
        # than abort the freeze; the frozen artifact stays correct, only its
        # launch choices are untuned for uncovered keys.
        try:
            tuner(model, level, device)
        except (ImportError, RuntimeError):
            log.warning(
                "Autotuner %r failed; keeping the default launch choices.",
                name,
                exc_info=True,
            )
