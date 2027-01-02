# SPDX-License-Identifier: LGPL-3.0-or-later

import os
from pathlib import (
    Path,
)


def model_dir(*, create: bool = False) -> Path:
    """Locate the build's model directory, creating it only for generators."""
    directory = Path(os.environ["DEEPMD_TEST_MODEL_DIR"]).resolve()
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory
