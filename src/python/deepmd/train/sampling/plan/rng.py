# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared data sampling stream and its checkpoint representation."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)

import numpy as np

# Training checkpoints encode the MT19937 state used by RandomState.
_stream: ContextVar[np.random.RandomState] = ContextVar(
    "data_stream", default=np.random.RandomState()
)


@contextmanager
def use(stream: np.random.RandomState) -> Iterator[None]:
    """Bind source selection and shuffling to one validation task."""
    token = _stream.set(stream)
    try:
        yield
    finally:
        _stream.reset(token)


def choice(
    a: np.ndarray | int,
    size: int | tuple[int, ...] | None = None,
    replace: bool = True,
    p: np.ndarray | None = None,
) -> np.ndarray | int:
    """Draw from a vector or a range with optional sampling probabilities."""
    return _stream.get().choice(a, size=size, replace=replace, p=p)


def random(size: int | tuple[int, ...] | None = None) -> float | np.ndarray:
    """Draw independent uniform samples on the half-open interval [0, 1)."""
    return _stream.get().random_sample(size)


def seed(val: int | list[int] | None = None) -> None:
    """Seed the shared stream for the current rank."""
    _stream.get().seed(val)


def shuffle(x: np.ndarray) -> None:
    """Shuffle rows in place."""
    _stream.get().shuffle(x)


def get_state(stream: np.random.RandomState | None = None) -> tuple:
    """Return the generator state using checkpoint-safe Python values."""
    if stream is None:
        stream = _stream.get()
    kind, keys, pos, has_gauss, cached_gaussian = stream.get_state()
    return kind, keys.tolist(), int(pos), int(has_gauss), float(cached_gaussian)


def numpy_state(state: tuple) -> tuple:
    """Validate the saved MT19937 stream before changing a reader or generator."""
    kind, keys, pos, has_gauss, cached_gaussian = state
    # RandomState also accepts three-item legacy tuples, ignores excess keys
    # and permits positions outside its state vector.
    if (
        kind != "MT19937"
        or not isinstance(keys, list)
        or len(keys) != 624
        or any(type(key) is not int or not 0 <= key < 2**32 for key in keys)
        or type(pos) is not int
        or not 0 <= pos <= len(keys)
        or has_gauss not in (0, 1)
    ):
        raise ValueError("Invalid MT19937 state.")
    return (
        kind,
        np.asarray(keys, dtype=np.uint32),
        pos,
        int(has_gauss),
        float(cached_gaussian),
    )


def set_state(state: tuple) -> None:
    """Restore a state returned by :func:`get_state`."""
    _stream.get().set_state(numpy_state(state))


def data_child_seeds(seed: int | None, count: int) -> list[int]:
    """Derive independent selection streams for nodes in a dataset hierarchy."""
    if not count:
        return []
    if seed is None:
        seed = int(choice(2**32))
    return [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(seed).spawn(count)
    ]
