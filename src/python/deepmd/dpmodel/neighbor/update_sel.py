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
    ) -> None:
        self._get_data = cache(get_data) if get_data is not None else None
        self._data_types = type_map or []
        self._model_types = self._data_types
        self._stats: dict[tuple[float, bool], tuple[float, np.ndarray]] = {}

    @property
    def min_nbor_dist(self) -> float | None:
        """Smallest measured distance in Å, or None for an unmeasured task."""
        return min((distance for distance, _ in self._stats.values()), default=None)

    def for_types(self, type_map: list[str] | None) -> UpdateSel:
        """Share the task survey while presenting counts in a component's order."""
        if not type_map or type_map == self._model_types:
            return self
        component = copy(self)
        component._model_types = type_map
        return component

    def update_one_sel(
        self,
        rcut: float,
        sel: int | list[int] | str,
        *,
        mixed_type: bool,
    ) -> int | list[int]:
        """Estimate automatic capacities or check supplied limits for overflow."""
        if isinstance(sel, str):
            ratio = parse_auto_sel_ratio(sel)
            counts = self._counts(rcut, mixed_type)
            limits = [self.wrap_up_4(count * ratio) for count in counts]
            return limits[0] if mixed_type else limits
        if self._get_data is None:
            return sel

        counts = self._counts(rcut, mixed_type)
        limits = [sel] if isinstance(sel, int) else sel
        if mixed_type:
            limits = [sum(limits)]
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
