# SPDX-License-Identifier: LGPL-3.0-or-later
"""Row ownership and site mappings for partitioned neighborhoods."""

from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
    Protocol,
)

import array_api_compat

from deepmd.atomistic.quantities import (
    Array,
)


class RowExchange(Protocol):
    """Refresh halo features with an adjoint that accumulates on their owners."""

    def exchange(self, rows: Array, /, *, accumulation_dtype: Any = None) -> Array:
        """Refresh contiguous rows, returning the precision of the owner sum.

        Transport reads the original feature dtype. An optional wider result
        keeps the transpose in that precision until all copies have returned.
        """
        ...


class FrameExchange(RowExchange, Protocol):
    """Share the long-range interactions of one partitioned frame."""

    owned: int

    def frame_sum(self, share: Array) -> Array:
        """Sum shares of the same physical frame across all domains."""
        ...

    def sum_sources(
        self, owned: Array, interaction: Callable[[Array, Array, bool], Array]
    ) -> Array:
        """Sum each owned target's interactions with all sources in the frame."""
        ...


@dataclass(frozen=True, slots=True)
class SiteExchange:
    """Map each physical communication row to one real and one virtual site.

    The two columns of ``pairs`` index the descriptor's node table, excluding
    isolated reference rows. The transport retains physical atom order.
    """

    physical: RowExchange
    pairs: Array

    def exchange(self, rows: Array, /, *, accumulation_dtype: Any = None) -> Array:
        """Exchange both sites together, leaving isolated reference rows local."""
        xp = array_api_compat.array_namespace(rows)
        # Keep an explicit atom axis even when a domain has no rows.
        paired = rows[self.pairs]
        shape = (self.pairs.shape[0], 2 * rows.shape[1])
        received = self.physical.exchange(
            xp.reshape(paired, shape), accumulation_dtype=accumulation_dtype
        )
        result = xp.astype(rows, received.dtype, copy=True)
        result[self.pairs] = xp.reshape(received, paired.shape)
        return result


def has_local_mapping(exchange: RowExchange) -> bool:
    """Whether every image has an owner in the same batch."""
    physical = exchange.physical if isinstance(exchange, SiteExchange) else exchange
    return getattr(physical, "owner_index", None) is not None
