# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared data sampling stream and its checkpoint representation."""

import numpy as np

# Training checkpoints encode the MT19937 state used by RandomState.
_stream = np.random.RandomState()


def choice(
    a: np.ndarray | int,
    size: int | tuple[int, ...] | None = None,
    replace: bool = True,
    p: np.ndarray | None = None,
) -> np.ndarray | int:
    """Draw from a vector or a range with optional sampling probabilities."""
    return _stream.choice(a, size=size, replace=replace, p=p)


def random(size: int | tuple[int, ...] | None = None) -> float | np.ndarray:
    """Draw independent uniform samples on the half-open interval [0, 1)."""
    return _stream.random_sample(size)


def seed(val: int | list[int] | None = None) -> None:
    """Seed the shared stream for the current rank."""
    _stream.seed(val)


def shuffle(x: np.ndarray) -> None:
    """Shuffle rows in place."""
    _stream.shuffle(x)


def get_state() -> tuple:
    """Return the generator state using checkpoint-safe Python values."""
    kind, keys, pos, has_gauss, cached_gaussian = _stream.get_state()
    return kind, keys.tolist(), int(pos), int(has_gauss), float(cached_gaussian)


def set_state(state: tuple) -> None:
    """Restore a state returned by :func:`get_state`."""
    kind, keys, pos, has_gauss, cached_gaussian = state
    _stream.set_state(
        (kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached_gaussian)
    )
