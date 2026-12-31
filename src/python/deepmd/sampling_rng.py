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


def numpy_state(state: tuple) -> tuple:
    """Validate the saved MT19937 stream before changing a reader or generator."""
    kind, keys, pos, has_gauss, cached_gaussian = state
    keys = np.asarray(keys, dtype=np.uint32)
    # RandomState also accepts three-item legacy tuples, ignores excess keys
    # and permits positions outside its state vector.
    if (
        kind != "MT19937"
        or keys.shape != (624,)
        or type(pos) is not int
        or not 0 <= pos <= len(keys)
        or has_gauss not in (0, 1)
    ):
        raise ValueError("Invalid MT19937 state.")
    return kind, keys, pos, int(has_gauss), float(cached_gaussian)


def set_state(state: tuple) -> None:
    """Restore a state returned by :func:`get_state`."""
    _stream.set_state(numpy_state(state))
