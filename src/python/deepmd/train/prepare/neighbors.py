# SPDX-License-Identifier: LGPL-3.0-or-later
"""Survey sampled geometries for neighbor selection and distance calibration."""

from __future__ import (
    annotations,
)

import logging
from copy import (
    copy,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.data.reading.fields import (
    check_type_map_consistency,
)
from deepmd.dpmodel.composition.models.spin_types import (
    virtual_neighbor_slots,
)
from deepmd.dpmodel.neighbor.local.capacity import (
    parse_auto_sel_ratio,
)
from deepmd.dpmodel.options.model.spin import (
    DEFAULT_SPIN_SCHEME,
    parse_spin_scheme,
)
from deepmd.execution.geometry.statistics import (
    NeighborStat,
    NeighborStatDP,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    import numpy as np

    from deepmd.train.sampling.lmdb.plan import (
        LmdbDataReader,
    )
    from deepmd.train.sampling.npy.stream import (
        DeepmdData,
    )

log = logging.getLogger(__name__)


@dataclass
class NeighborStatData:
    """Geometry sources for cutoff selection and distance calibration."""

    sources: list[DeepmdData | LmdbDataReader]
    training: bool

    def get_ntypes(self) -> int:
        return max(source.get_ntypes() for source in self.sources)

    def get_type_map(self) -> list[str]:
        return check_type_map_consistency(
            [source.get_type_map() for source in self.sources]
        )

    def iter_neighbor_sets(
        self,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
        """Yield coordinates, atom types, optional cells and source names."""
        found = False
        for source in self.sources:
            for geometry in source.iter_neighbor_sets(training=self.training):
                found = True
                yield geometry
        if self.training and not found:
            raise RuntimeError(
                "No training frames remain for neighbor statistics. "
                "Check the minimum pair distance filter and numb_copy."
            )


class UpdateSel:
    """Resolve neighbor capacities for all components of one training task.

    The data source opens on the first measurement. Components with the same
    cutoff and type grouping share the measured counts, even when their
    capacity multipliers differ. An absent source disables measurement.
    """

    neighbor_stat = NeighborStatDP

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
        self._virtual = (
            spin is not None
            and parse_spin_scheme(spin.get("scheme", DEFAULT_SPIN_SCHEME)) is None
        )
        self._stats: dict[tuple[float, bool], tuple[float, np.ndarray]] = {}
        self._children: dict[tuple[str, int | None, tuple[str, ...]], UpdateSel] = {}
        self._pooled_counts: Callable[[float, bool], list[int]] | None = None

    @staticmethod
    def share_counts(components: list[UpdateSel]) -> None:
        """Share per-species maxima without mixing task-local minimum distances."""
        if len(components) < 2:
            return
        if any(item._model_types != components[0]._model_types for item in components):
            raise ValueError("Shared descriptors require the same ordered type map.")

        surveys = [copy(item) for item in components]

        @cache
        def pooled_counts(rcut: float, mixed_type: bool) -> list[int]:
            counts = (item._counts(rcut, mixed_type) for item in surveys)
            return [max(column) for column in zip(*counts, strict=True)]

        for item in components:
            item._pooled_counts = pooled_counts

    @property
    def min_nbor_dist(self) -> float | None:
        """Smallest measured distance in Å, or None for an unmeasured task."""
        return min((distance for distance, _ in self._stats.values()), default=None)

    def child(
        self, key: str, index: int | None = None, *, type_map: list[str] | None = None
    ) -> UpdateSel:
        """Share measured data and bind a child's element order and saved layout."""
        types = type_map or self._model_types
        position = (key, index, tuple(types))
        if position in self._children:
            return self._children[position]
        recorded = self._recorded.get(key)
        if index is not None:
            recorded = recorded[index] if recorded and index < len(recorded) else None
        component = copy(self)
        self._children[position] = component
        component._children = {}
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
                counts = (self._pooled_counts or self._counts)(rcut, mixed_type)
                limits = [self.wrap_up_4(count * ratio) for count in counts]
                if not any(limits):
                    log.warning(
                        "Automatic %s produced no slots at %.6g Å with counts %s "
                        "and factor %.6g. For a descriptor requiring a positive total, "
                        "check the data and cutoff or specify explicit capacities.",
                        field,
                        rcut,
                        counts,
                        ratio,
                    )
                return limits[0] if mixed_type else limits
            sel = copy(saved)
        elif isinstance(saved, (int, list)):
            # Equal total widths can still allocate different species to the
            # statistics and weights of a bounded descriptor.
            if self._slot_layout(sel, mixed_type, config) != self._slot_layout(
                saved, mixed_type, config
            ):
                raise ValueError(
                    f"Cannot restore with {field}={sel}. "
                    f"The checkpoint requires {field}={saved}."
                )
        if isinstance(saved, (int, list)) or self._get_data is None:
            return sel

        counts = self._counts(rcut, mixed_type)
        limits = [sel] if isinstance(sel, int) else sel
        if mixed_type:
            total = sum(limits)
            if total and counts[0] > total:
                log.warning(
                    "The largest neighborhood contains %d atoms within %g Å, "
                    "exceeding %s=%d.",
                    counts[0],
                    rcut,
                    field,
                    total,
                )
            return sel

        # Only physical species appear in the survey. A zero quota excludes
        # the species, and virtual slots have no separate observed counts.
        for index, limit in enumerate(limits[: len(counts)]):
            if limit and counts[index] > limit:
                log.warning(
                    "The largest neighborhood contains %d atoms of type %d "
                    "within %g Å, exceeding %s[%d]=%d.",
                    counts[index],
                    index,
                    rcut,
                    field,
                    index,
                    limit,
                )
        return sel

    def _slot_layout(
        self, sel: int | list[int], mixed_type: bool, config: dict
    ) -> list[int]:
        """Compare restart capacities in the slot order seen by the descriptor."""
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
        data = self._get_data()
        source_types = (
            self._data_types if mixed_type else data.get_type_map() or self._data_types
        )
        key = (rcut, mixed_type)
        if key not in self._stats:
            self._stats[key] = self.neighbor_stat.measure(
                data, source_types, rcut, mixed_type=mixed_type
            )
        counts = self._stats[key][1]
        if mixed_type or not self._model_types:
            return counts
        if len(counts) != len(source_types):
            raise ValueError(
                f"Neighbor statistics measured {len(counts)} atom types, "
                f"but type_map {source_types} defines {len(source_types)}."
            )
        if self._model_types == source_types:
            return counts
        # Align measured counts to the component's type order, zeroing absent species.
        by_type = dict(zip(source_types, counts, strict=True))
        return [by_type.get(element, 0) for element in self._model_types]

    @staticmethod
    def wrap_up_4(value: float) -> int:
        """Discard the fractional part before rounding up to a multiple of four."""
        return 4 * ((int(value) + 3) // 4)


class DeviceUpdateSel(UpdateSel):
    """Resolve neighbor limits with device-batched distance calculations."""

    neighbor_stat = NeighborStat
