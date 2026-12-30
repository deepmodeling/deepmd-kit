# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import logging
import math
from copy import (
    copy,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.neighbor.neighbor_stat import (
    NeighborStat,
)
from deepmd.dpmodel.spin import (
    DEFAULT_SPIN_SCHEME,
    is_native_spin_scheme,
    virtual_neighbor_slots,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    import numpy as np

    from deepmd.data.array.system import (
        DeepmdDataSystem,
    )
    from deepmd.data.sources import (
        NeighborStatData,
    )

log = logging.getLogger(__name__)


def parse_auto_sel_ratio(sel: str) -> float:
    """Read the multiplier of an automatic selection specification."""
    words = sel.split(":") if isinstance(sel, str) else []
    if not words or words[0] != "auto" or len(words) > 2:
        raise RuntimeError(f"invalid auto sel format {sel}")
    ratio = 1.1 if len(words) == 1 else float(words[1])
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError(
            f"Expected a positive finite selection multiplier, got {sel!r}"
        )
    return ratio


class UpdateSel:
    """Resolve neighbor capacities for all components of one training task.

    The data source opens on the first measurement. Components with the same
    cutoff and type grouping share the measured counts, even when their
    capacity multipliers differ. An absent source disables measurement.
    """

    neighbor_stat = NeighborStat

    def __init__(
        self,
        get_data: Callable[[], NeighborStatData] | None = None,
        type_map: list[str] | None = None,
        *,
        recorded: dict | None = None,
    ) -> None:
        self._get_data = cache(get_data) if get_data is not None else None
        self._data_types = type_map or []
        self._model_types = self._data_types
        self._recorded = recorded or {}
        spin = self._recorded.get("spin")
        self._virtual = spin is not None and not is_native_spin_scheme(
            spin.get("scheme", DEFAULT_SPIN_SCHEME)
        )
        self._stats: dict[tuple[float, bool], tuple[float, np.ndarray]] = {}

    @property
    def min_nbor_dist(self) -> float | None:
        """Smallest measured distance in Å, or None for an unmeasured task."""
        return min((distance for distance, _ in self._stats.values()), default=None)

    def child(
        self, key: str, index: int | None = None, *, type_map: list[str] | None = None
    ) -> UpdateSel:
        """Share measured data and bind a child's element order and saved layout."""
        recorded = self._recorded.get(key)
        if index is not None:
            recorded = recorded[index] if recorded and index < len(recorded) else None
        types = type_map or self._model_types
        if not self._recorded and types == self._model_types:
            return self
        component = copy(self)
        component._model_types = types
        component._recorded = recorded or {}
        return component

    def capacity(
        self,
        config: dict,
        *,
        mixed_type: bool,
        field: str = "sel",
        cutoff: str = "rcut",
    ) -> int | list[int]:
        """Preserve saved neighbor slots or estimate the capacity of a fresh model."""
        rcut, sel = config[cutoff], config[field]
        saved = self._recorded.get(field)
        if isinstance(sel, str):
            ratio = parse_auto_sel_ratio(sel)
            if not isinstance(saved, (int, list)):
                counts = self._counts(rcut, mixed_type)
                limits = [self.wrap_up_4(count * ratio) for count in counts]
                return limits[0] if mixed_type else limits
            sel = copy(saved)
        elif isinstance(saved, (int, list)):
            # Equal total widths can still allocate different species to the
            # statistics and weights of a bounded descriptor.
            if self._limits(sel, mixed_type, config) != self._limits(
                saved, mixed_type, config
            ):
                raise ValueError(
                    f"Cannot restart with {field}={sel}. "
                    f"The checkpoint requires {field}={saved}."
                )
        if self._get_data is None:
            return sel

        counts = self._counts(rcut, mixed_type)
        limits = self._limits(sel, mixed_type, config)
        for index, (count, limit) in enumerate(zip(counts, limits, strict=False)):
            # A zero quota explicitly excludes a species.
            if limit and count > limit:
                log.warning(
                    "sel of type %d is not enough! The expected value is "
                    "not less than %d, but you set it to %d. The accuracy "
                    "of your model may get worse.",
                    index,
                    count,
                    limit,
                )
        return sel

    def _limits(
        self, sel: int | list[int], mixed_type: bool, config: dict
    ) -> list[int]:
        limits = [sel] if isinstance(sel, int) else sel
        if mixed_type:
            return [sum(limits)]
        if self._virtual:
            return virtual_neighbor_slots(
                config["type"], limits, len(self._model_types)
            )
        return limits

    def _counts(self, rcut: float, mixed_type: bool) -> np.ndarray | list[int]:
        if self._get_data is None:
            raise ValueError(
                "Neighbor selection 'auto' or 'auto:factor' requires statistics. "
                "Set explicit counts or omit --skip-neighbor-stat."
            )
        key = (rcut, mixed_type)
        if key not in self._stats:
            self._stats[key] = self.get_nbor_stat(
                self._get_data(), self._data_types, rcut, mixed_type=mixed_type
            )
        counts = self._stats[key][1]
        if mixed_type or not self._data_types or self._model_types == self._data_types:
            return counts
        # A component can also support elements absent from the parent task.
        by_type = dict(zip(self._data_types, counts, strict=True))
        return [by_type.get(element, 0) for element in self._model_types]

    def wrap_up_4(self, xx: float) -> int:
        return 4 * ((int(xx) + 3) // 4)

    def get_nbor_stat(
        self,
        train_data: DeepmdDataSystem | NeighborStatData,
        type_map: list[str] | None,
        rcut: float,
        mixed_type: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Get the neighbor statistics of the data.

        Parameters
        ----------
        train_data : DeepmdDataSystem or NeighborStatData
            The training data.
        type_map : Optional[list[str]]
            The type map.
        rcut : float
            The cutoff radius.
        mixed_type : bool, optional
            Whether to mix the types.

        Returns
        -------
        min_nbor_dist : float
            The minimum neighbor distance.
        max_nbor_size : np.ndarray
            The maximum neighbor size.
        """
        map_ntypes = 0 if type_map is None else len(type_map)
        ntypes = max(map_ntypes, train_data.get_ntypes())
        neistat = self.neighbor_stat(ntypes, rcut, mixed_type=mixed_type)
        return neistat.get_stat(train_data)

    def get_min_nbor_dist(
        self,
        train_data: DeepmdDataSystem | NeighborStatData,
    ) -> float:
        min_nbor_dist, _ = self.get_nbor_stat(
            train_data,
            None,  # type_map doesn't affect min_nbor_dist
            1e-6,  # we don't need the max_nbor_size
            mixed_type=True,  # mixed_types doesn't affect min_nbor_dist
        )
        return min_nbor_dist
