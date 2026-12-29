# SPDX-License-Identifier: LGPL-3.0-or-later
"""Slot multiplicities for tabulated environment contractions."""

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_maximum_at,
    xp_take_rows,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    segment_sum,
)


def sorted_sentinel(env: Array, last_radial: Array) -> Array:
    """Identify rows repeated to the end of a sorted table contraction."""
    xp = array_api_compat.array_namespace(env)
    return (env[..., 0] == last_radial) & xp.all(env[..., 1:4] == 0, axis=-1)


def sorted_multiplicity(
    dst: Array,
    slot: Array,
    env: Array,
    multiplicity: Array,
    count: Array,
    width: int,
    *,
    vacant_last: Array | None = None,
) -> tuple[Array, Array]:
    """Fold each sorted table contraction at its first padding sentinel.

    The sorted tabulation operator identifies padding by comparing a row's
    radial value to the last slot and requiring zero angular components.
    It repeats the first such row for the entire suffix, including any real
    neighbors after a hole. The comparison uses normalized environment rows.

    Parameters
    ----------
    dst, slot : Array
        Center and first slot of each run, both with shape (R,).
    env : Array
        Normalized environment rows with shape (R, 4).
    multiplicity : Array
        Lengths of runs with shape (R,). The runs partition the slots of
        each center, including vacancies unless handled separately.
    count : Array
        Occupied counts with shape (N,), defining the center axis.
    width : int
        Number of slots in the contraction.
    vacant_last : Array, optional
        Last radial value per center with shape (N,) for contractions that
        sum a vacant suffix separately. Used only when count is below width.

    Returns
    -------
    weight : Array
        Adjusted multiplicities with shape (R,). Rows after the sentinel
        have multiplicity zero.
    tail : Array
        Number of folded slots with shape (N,). A nonzero value also
        consumes any separately represented vacant suffix.
    """
    xp = array_api_compat.array_namespace(env)
    remaining = width - slot
    radial = env[:, 0]
    last = segment_sum(
        xp.where(remaining == multiplicity, radial, xp.zeros_like(radial)),
        dst,
        count.shape[0],
    )
    if vacant_last is not None:
        last = xp.where(count < width, vacant_last, last)
    sentinel = sorted_sentinel(env, xp_take_rows(last, dst))
    # The earliest matching slot has the longest remaining suffix.
    tail = xp_maximum_at(
        xp.zeros_like(count),
        dst,
        xp.where(sentinel, remaining, xp.zeros_like(remaining)),
    )
    length = xp_take_rows(tail, dst)
    weight = xp.where(
        remaining > length,
        multiplicity,
        xp.where(remaining == length, length, xp.zeros_like(length)),
    )
    return weight, tail
