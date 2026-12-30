# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read the named arrays shipped with deployment test models."""

from pathlib import (
    Path,
)

import numpy as np


def read_expected_ref(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read unique sections and fields from a deployment reference file."""
    sections: dict[str, dict[str, np.ndarray]] = {}
    section = None
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                if section in sections:
                    raise ValueError(f"Duplicate section {line} in {path}")
                sections[section] = {}
                continue
            if section is None:
                raise ValueError(f"Array '{line}' before any [section] in {path}")
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"Expected '<name> <count>' in {path}, got '{line}'")
            key, count = fields
            if key in sections[section]:
                raise ValueError(f"Duplicate field '{key}' in [{section}] in {path}")
            size = int(count)
            if size < 0:
                raise ValueError(f"Array '{key}' has negative count {size} in {path}")
            values = np.fromiter(stream, dtype=np.float64, count=size)
            sections[section][key] = values
    return sections
