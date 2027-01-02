# SPDX-License-Identifier: LGPL-3.0-or-later
"""The installed driver and model directory select the native integration run."""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def require_ipi() -> None:
    if not os.environ.get("DEEPMD_TEST_MODEL_DIR"):
        pytest.skip("Set DEEPMD_TEST_MODEL_DIR and add the installed dp_ipi to PATH")
