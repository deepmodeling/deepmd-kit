# SPDX-License-Identifier: LGPL-3.0-or-later
"""Data sources for sampling and decoding checks."""

import pytest


@pytest.fixture(scope="module")
def mixed_nloc_lmdb(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Store groups of six, nine and twelve atoms in a module-local database."""
    from ...cases.data.lmdb import (
        _create_mixed_nloc_lmdb,
    )

    return _create_mixed_nloc_lmdb(str(tmp_path_factory.mktemp("data") / "mixed"))
