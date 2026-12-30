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
from functools import (
    lru_cache,
    partial,
)
from typing import (
    TYPE_CHECKING,
    Generic,
    TypeVar,
)

import torch

from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)
from deepmd.execution.kernels.dispatch import (
    triton_infer_level,
    tuning_device,
)
from deepmd.execution.runtime.cache import (
    BoundedCache,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

if TYPE_CHECKING:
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


_Config = TypeVar("_Config")
_Shape = tuple[int, ...]


class LaunchTables(Generic[_Config]):
    """Keep the built-in and measured launch tables local to each CUDA device.

    The longest whole-token GPU prefix selects the built-in defaults. Runtime
    measurements override those entries, including explicit default wins.
    """

    def __init__(
        self,
        families: tuple[str, ...],
        builtins: dict[str, dict[str, dict[_Shape, _Config]]],
    ) -> None:
        self.families = families
        self.builtins = builtins

    @lru_cache
    def _device(self, index: int | None) -> dict[str, ChainMap[_Shape, _Config]]:
        name = "" if index is None else torch.cuda.get_device_name(index)
        candidates = (
            gpu for gpu in self.builtins if name == gpu or name.startswith(f"{gpu} ")
        )
        defaults = self.builtins.get(max(candidates, key=len, default=""), {})
        return {
            family: ChainMap(BoundedCache(), defaults.get(family, {}))
            for family in self.families
        }

    def entries(
        self, family: str, device: torch.device | None = None
    ) -> ChainMap[_Shape, _Config]:
        """Use a deployment target while tracing, otherwise the live tensor device."""
        return self._device(tuning_device(device))[family]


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
        lower_kind = "graph" if route.evaluator == "graph" else CANONICAL_LOWER_KIND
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
