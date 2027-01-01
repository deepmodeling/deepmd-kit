# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify CUDA execution and force training in an installed NVIDIA wheel."""

from pathlib import (
    Path,
)

import pytest

from tests.integration.packaging.wheel.check_cuda import (
    force_training_and_prediction,
)


@pytest.mark.cuda_default_ci
@pytest.mark.usefixtures("tf32_disabled")
def test_cuda_force_training_and_prediction(tmp_path: Path) -> None:
    force_training_and_prediction(tmp_path / "force.pt")
