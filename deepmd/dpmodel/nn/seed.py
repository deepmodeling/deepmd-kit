# SPDX-License-Identifier: LGPL-3.0-or-later
import hashlib
from typing import (
    overload,
)


def stream_entropy(value: int | str | None) -> int:
    """Return stable entropy for a seed or stream label across processes."""
    if value is None:
        return 0
    if isinstance(value, int):
        return abs(int(value))
    digest = hashlib.blake2b(str(value).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


@overload
def child_seed(seed: None, idx: int) -> None: ...


@overload
def child_seed(seed: int | list[int], idx: int) -> list[int]: ...


def child_seed(seed: int | list[int] | None, idx: int) -> list[int] | None:
    """Generate a child seed from a parent seed.

    Parameters
    ----------
    seed
        The parent seed.
    idx
        The index of the child seed.

    Returns
    -------
    Optional[list[int]]
        The child seed.
    """
    # See https://numpy.org/doc/stable/reference/random/parallel.html#sequence-of-integer-seeds
    if seed is None:
        return None
    elif isinstance(seed, int):
        return [idx, seed]
    elif isinstance(seed, list):
        return [idx, *seed]
    else:
        raise TypeError(f"seed must be int or list, not {type(seed)}")
