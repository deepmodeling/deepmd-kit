# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded storage for compiled graphs, kernel settings and batch sizes."""

from collections import (
    OrderedDict,
)
from typing import (
    TypeVar,
)

_K = TypeVar("_K")
_V = TypeVar("_V")


class BoundedCache(OrderedDict[_K, _V]):
    """Evict the oldest entry on insertion without mutating the cache on hits."""

    def __init__(self, capacity: int = 128) -> None:
        super().__init__()
        self.capacity = capacity

    def __setitem__(self, key: _K, value: _V) -> None:
        super().__setitem__(key, value)
        if len(self) > self.capacity:
            self.popitem(last=False)
