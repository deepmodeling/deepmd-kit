# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generated deployment archives and sidecar references shared with the SDK."""

import json
import os
import zipfile
from pathlib import (
    Path,
)

import pytest

from ...cases.paths import (
    model_dir,
)

if not os.environ.get("DEEPMD_TEST_MODEL_DIR"):
    pytest.skip(
        "Set DEEPMD_TEST_MODEL_DIR to the CMake test models", allow_module_level=True
    )

MODEL_DIR = model_dir()


def model_metadata(path: Path) -> dict:
    """Read deployment metadata without loading the Python inference runtime."""
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("model/extra/metadata.json"))


def check_halo_model(path: Path, *, graph: bool = False) -> None:
    """Graph models carry a separate communication program for halo exchange."""
    metadata = model_metadata(path)
    assert metadata["lower_input_kind"] == ("graph" if graph else "dpa_canonical")
    assert metadata["has_message_passing"]
    assert metadata["has_comm_artifact"] == graph
