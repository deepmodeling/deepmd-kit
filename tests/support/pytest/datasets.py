# SPDX-License-Identifier: LGPL-3.0-or-later
"""Data sources for sampling and decoding checks."""

from collections.abc import (
    Iterator,
)

import pytest


@pytest.fixture(scope="module")
def mixed_nloc_lmdb(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Store groups of six, nine and twelve atoms in a module-local database."""
    from tests.cases.sources.lmdb import (
        _create_mixed_nloc_lmdb,
    )

    return _create_mixed_nloc_lmdb(str(tmp_path_factory.mktemp("data") / "mixed"))


@pytest.fixture
def preserve_data_rng() -> Iterator[None]:
    """Restore the incoming stream even when a sampling assertion fails."""
    from deepmd.train.sampling.plan import rng as sampling_rng

    state = sampling_rng.get_state()
    try:
        yield
    finally:
        sampling_rng.set_state(state)
