# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transform the physical inputs of a fixed statistical sample."""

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


def map_stat_sampler(
    sampler: Callable[[], list[dict]], transform: Callable[[dict], dict]
) -> Callable[[], list[dict]]:
    """Transform both ordinary and supplemental rows."""

    @cache
    def sample() -> list[dict]:
        source = sampler()
        rows = [transform(row) for row in source]
        if not isinstance(source, StatSample):
            return rows

        read = source.supplement

        def supplement(keys: frozenset[str]) -> OutputRows:
            return [(transform(row), fields) for row, fields in read(keys)]

        return StatSample(rows, supplement)

    # Descriptor coverage and output-cache selection precede the first draw.
    sample.query_type = getattr(sampler, "query_type", None)
    sample.label_keys = getattr(sampler, "label_keys", None)
    return sample
