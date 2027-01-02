# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generated deployment archives and sidecar references shared with the SDK."""

import os
from pathlib import (
    Path,
)

import pytest

from tests.support.deployment.artifacts.paths import (
    model_dir,
)

if not os.environ.get("DEEPMD_TEST_MODEL_DIR"):
    pytest.skip(
        "Set DEEPMD_TEST_MODEL_DIR to the generated deployment models",
        allow_module_level=True,
    )

MODEL_DIR = model_dir()


def check_halo_model(path: Path) -> None:
    """Require an actual CUDA domain program with declared exchange rules."""
    from deepmd.deploy.package import (
        inspect,
    )

    assert any(
        entry.device == "cuda" and entry.layout == "domain" and entry.exchange
        for entry in inspect(path).entries
    ), path
