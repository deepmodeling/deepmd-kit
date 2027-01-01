# SPDX-License-Identifier: LGPL-3.0-or-later

import os
from importlib.util import (
    find_spec,
)

import pytest

# Loading Triton's native library after TensorFlow can crash the process
# before pytest finishes collecting tests from both backends.
if find_spec("triton") is not None and find_spec("tensorflow") is not None:
    import triton  # noqa: F401

if os.environ.get("DP_CI_IMPORT_PADDLE_BEFORE_TF", "0") == "1":
    # Paddle must be loaded before TensorFlow in the CI test process.
    import paddle  # noqa: F401
    import tensorflow  # noqa: F401


def pytest_configure(config: pytest.Config) -> None:
    """Register device selection for the Python CI matrix."""
    config.addinivalue_line(
        "markers",
        "cpu_ci: cover this device-independent case in CPU CI only",
    )
