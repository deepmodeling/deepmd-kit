# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generated deployment archives and sidecar references shared with the SDK."""

import os
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.paths import (
    model_dir,
)

if not os.environ.get("DEEPMD_TEST_MODEL_DIR"):
    pytest.skip(
        "Set DEEPMD_TEST_MODEL_DIR to the CMake test models", allow_module_level=True
    )

MODEL_DIR = model_dir()


def read_expected_ref(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Parse a sidecar reference file into ``{section: {array_name: np.ndarray}}``."""
    sections = {}
    current_section = None
    with open(path) as fp:
        lines = fp.readlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line[1:-1]
            sections[current_section] = {}
            continue
        if current_section is None:
            raise ValueError(f"array '{line}' before any [section] in {path}")
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"invalid array header '{line}' in {path}; expected '<name> <count>'"
            )
        key, count = parts
        n = int(count)
        if n < 0:
            raise ValueError(f"array '{key}' has negative count {n} in {path}")
        if i + n > len(lines):
            raise ValueError(
                f"array '{key}' expects {n} values, but only {len(lines) - i} remain in {path}"
            )
        values = [float(lines[i + j].strip()) for j in range(n)]
        i += n
        sections[current_section][key] = np.array(values, dtype=np.float64)
    return sections
