# SPDX-License-Identifier: LGPL-3.0-or-later
"""Partition independent study groups before arranging frames for computation."""

from collections.abc import (
    Sequence,
)

import numpy as np


def shuffled_groups(groups: Sequence[str], seed: int) -> list[str]:
    """Shuffle unique group identities independently of frame and input order."""
    if any(not isinstance(name, str) or not name.strip() for name in groups):
        raise ValueError("Each study group needs a nonempty string identifier.")
    names = sorted(set(groups))
    np.random.default_rng(seed).shuffle(names)
    return names


def partition(
    groups: Sequence[str], *, test_size: float, valid_size: float, seed: int
) -> tuple[set[str], set[str], set[str]]:
    """Hold out test groups, then split the remainder into train and validation."""
    if not 0 <= test_size < 1 or not 0 < valid_size < 1:
        raise ValueError("Expected 0 <= test_size < 1 and 0 < valid_size < 1.")
    names = shuffled_groups(groups, seed)
    test_end = int(np.ceil(len(names) * test_size))
    valid_end = len(names) - int((len(names) - test_end) * (1 - valid_size))
    if valid_end >= len(names):
        raise ValueError("The requested split leaves no training groups.")
    return set(names[valid_end:]), set(names[test_end:valid_end]), set(names[:test_end])
