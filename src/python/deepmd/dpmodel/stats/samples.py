# SPDX-License-Identifier: LGPL-3.0-or-later
"""Lazy statistical samples and transformations of their physical inputs."""

from collections.abc import (
    Callable,
)
from functools import (
    cache,
)

# A supplemental frame contributes only to outputs missing from the original
# sample. Its other labels already have established sampling weights.
OutputRows = list[tuple[dict, frozenset[str]]]


class StatSample(list[dict]):
    """A fixed input sample with independent access to rare output labels."""

    def __init__(
        self,
        rows: list[dict],
        supplement: Callable[[frozenset[str]], OutputRows],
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
    after_merge
        Collect measurements that depend on pooled input statistics. The
        caller runs them once the shared group has combined its observations.
    """

    def __init__(
        self,
        read: Callable[[], list[dict]],
        *,
        label_keys: frozenset[str] | None = None,
        query_type: int | None = None,
        after_merge: list[Callable[[], None]] | None = None,
    ) -> None:
        self._read = cache(read)
        self.label_keys = label_keys
        self.query_type = query_type
        self.after_merge = after_merge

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
    mappings inherit the query type without drawing the sample.
    """
    label_keys = None
    after_merge = None
    if isinstance(sampler, StatSampler):
        label_keys = sampler.label_keys
        after_merge = sampler.after_merge
        if query_type is None:
            query_type = sampler.query_type

    def sample() -> list[dict]:
        source = sampler() if callable(sampler) else sampler
        rows = [transform(row) for row in source]
        if not isinstance(source, StatSample):
            return rows

        read = source.supplement

        def supplement(keys: frozenset[str]) -> OutputRows:
            return [(transform(row), fields) for row, fields in read(keys)]

        return StatSample(rows, supplement)

    return StatSampler(
        sample, label_keys=label_keys, query_type=query_type, after_merge=after_merge
    )
