# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolation of the data sampler's process-wide random stream."""

from collections.abc import (
    Iterator,
)

import pytest

from deepmd.data import random as dp_random


@pytest.fixture
def preserve_data_rng() -> Iterator[None]:
    """Restore the incoming stream even when a sampling assertion fails."""
    state = dp_random.get_state()
    try:
        yield
    finally:
        dp_random.set_state(state)
