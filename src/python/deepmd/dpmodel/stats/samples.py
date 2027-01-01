# SPDX-License-Identifier: LGPL-3.0-or-later
"""Lazy statistical samples and transformations of their physical inputs."""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Protocol,
    Self,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
        Sequence,
    )

    import numpy as np

    from deepmd.dpmodel.stats.env_mat import (
        ParentNeighborhood,
    )

# A supplemental frame contributes only to outputs missing from the original
# sample. Its other labels already have established sampling weights.
OutputRows = list[tuple[dict, frozenset[str]]]


class StatCache(Protocol):
    """Calibration groups supplied by the training operation."""

    mode: str

    def __truediv__(self, key: str) -> Self: ...
    def scope(self, settings: dict) -> Self: ...
    def item_key(self, name: str, settings: dict) -> str: ...
    def load_required_items(
        self, names: Sequence[str]
    ) -> dict[str, np.ndarray] | None: ...
    def save_items(self, items: Mapping[str, np.ndarray]) -> None: ...
    def load_observed_types(self) -> list[str] | None: ...
    def save_observed_types(self, elements: list[str]) -> None: ...
    def load_output_stats(
        self, settings: Mapping[str, Mapping[str, np.ndarray]]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None: ...
    def save_output_stats(
        self,
        settings: Mapping[str, Mapping[str, np.ndarray]],
        bias: Mapping[str, np.ndarray],
        std: Mapping[str, np.ndarray],
    ) -> None: ...


class StatBatch(dict):
    """A rectangular sample with a source lookup for calibration diagnostics."""

    def __init__(self, columns: dict, describe_frame: Callable[[int], str]) -> None:
        super().__init__(columns)
        self.describe_frame = describe_frame


class StatSample(list[dict]):
    """A fixed input sample with independent access to rare output labels."""

    def __init__(
        self,
        rows: list[dict],
        supplement: Callable[[frozenset[str], Callable[[dict], bool]], OutputRows],
    ) -> None:
        super().__init__(rows)
        self.supplement = supplement


class StatSampler:
    """Read a sample once and expose its requirements before the first draw.

    Parameters
    ----------
    read
        Load the sample, optionally with supplemental output rows.
    label_keys
        Declared frame and atomic label names. An empty set disables output
        fitting. With no declaration, the sample columns determine coverage.
    query_type
        Center type assigned to grid points. Its cached environment moments
        require observations for every component.
    defer_grid
        Size reciprocal grids only after the final interaction kernels have
        been transferred and shared.
    after_merge
        Collect measurements that depend on pooled input statistics. The
        caller runs them once the shared group has combined its observations.
    selection
        Bounded parent neighborhood chain shared with descendant environment
        blocks, expressed in the current component's type order.
    pair_exclude_types
        Model-level excluded type pairs inherited from enclosing compositions,
        expressed in the current component's type order.
    """

    def __init__(
        self,
        read: Callable[[], list[dict]],
        *,
        label_keys: frozenset[str] | None = None,
        query_type: int | None = None,
        defer_grid: bool = False,
        after_merge: list[Callable[[], None]] | None = None,
        selection: ParentNeighborhood | None = None,
        pair_exclude_types: tuple[tuple[int, int], ...] = (),
    ) -> None:
        self._read = cache(read)
        self.label_keys = label_keys
        self.query_type = query_type
        self.defer_grid = defer_grid
        self.after_merge = after_merge
        self.selection = selection
        self.pair_exclude_types = pair_exclude_types

    def with_neighborhood(
        self,
        *,
        selection: ParentNeighborhood | None = None,
        pair_exclude_types: tuple[tuple[int, int], ...] = (),
    ) -> StatSampler:
        """Share the cached sample under a child's neighborhood context."""
        return StatSampler(
            self._read,
            label_keys=self.label_keys,
            query_type=self.query_type,
            defer_grid=self.defer_grid,
            after_merge=self.after_merge,
            selection=selection,
            pair_exclude_types=pair_exclude_types,
        )

    def clear(self) -> None:
        """Release the calibration sample and any unconsumed supplemental rows."""
        self._read.cache_clear()

    def __call__(self) -> list[dict]:
        """Return the same sample for all consumers of this sampler."""
        return self._read()


def map_stat_sampler(
    sampler: Callable[[], list[dict]] | list[dict],
    transform: Callable[[dict], dict],
    *,
    query_type: int | None = None,
) -> StatSampler:
    """Transform ordinary and supplemental rows, preserving label coverage.

    A mapping that introduces grid points supplies their center type. Further
    mappings inherit the query type and neighborhood context without drawing
    the sample.
    """
    label_keys = None
    after_merge = None
    selection = None
    pair_exclude_types: tuple[tuple[int, int], ...] = ()
    if isinstance(sampler, StatSampler):
        label_keys = sampler.label_keys
        after_merge = sampler.after_merge
        selection = sampler.selection
        pair_exclude_types = sampler.pair_exclude_types
        if query_type is None:
            query_type = sampler.query_type

    def mapped(row: dict) -> dict:
        # Physical input transforms preserve frame order and label ownership.
        result = transform(row)
        if isinstance(row, StatBatch) and result is not row:
            return StatBatch(result, row.describe_frame)
        return result

    def sample() -> list[dict]:
        source = sampler() if callable(sampler) else sampler
        rows = [mapped(row) for row in source]
        if not isinstance(source, StatSample):
            return rows

        read = source.supplement

        def supplement(
            keys: frozenset[str], eligible: Callable[[dict], bool]
        ) -> OutputRows:
            selected = read(keys, lambda row: eligible(mapped(row)))
            return [(mapped(row), fields) for row, fields in selected]

        return StatSample(rows, supplement)

    return StatSampler(
        sample,
        label_keys=label_keys,
        query_type=query_type,
        defer_grid=isinstance(sampler, StatSampler) and sampler.defer_grid,
        after_merge=after_merge,
        selection=selection,
        pair_exclude_types=pair_exclude_types,
    )
