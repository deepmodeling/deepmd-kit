# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolation of the data sampler's process-wide random stream."""

from collections.abc import (
    Iterator,
)

import pytest

from deepmd import (
    sampling_rng,
)


@pytest.fixture
def preserve_data_rng() -> Iterator[None]:
    """Restore the incoming stream even when a sampling assertion fails."""
    state = sampling_rng.get_state()
    try:
        yield
    finally:
        sampling_rng.set_state(state)
