# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
)

import pytest
import torch


@pytest.fixture(scope="package", autouse=True)
def require_explicit_device() -> Iterator[None]:
    """Reject implicit tensor placement only while running PT tests."""
    with torch.device("cuda:9999999"):
        yield
    torch.cuda.empty_cache()
