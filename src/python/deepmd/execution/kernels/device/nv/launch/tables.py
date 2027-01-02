# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-device kernel launch tables and isolated trial configurations."""

from __future__ import (
    annotations,
)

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

from deepmd.execution.runtime.cache import (
    BoundedCache,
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
