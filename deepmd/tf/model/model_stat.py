# SPDX-License-Identifier: LGPL-3.0-or-later
"""Alias for backward compatibility."""

from deepmd.dpmodel.stats.samples import (
    _make_all_stat_ref,
)
from deepmd.dpmodel.stats.samples import collect_batches as make_stat_input
from deepmd.dpmodel.stats.samples import (
    merge_sys_stat,
)

__all__ = [
    "_make_all_stat_ref",  # used by tests
    "make_stat_input",
    "merge_sys_stat",
]
