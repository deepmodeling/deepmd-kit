# SPDX-License-Identifier: LGPL-3.0-or-later
"""Locations of shared systems, examples and archived reference data."""

from pathlib import (
    Path,
)

CASES = Path(__file__).resolve().parents[1]
REPO_ROOT = CASES.parents[1]
EXAMPLES = REPO_ROOT / "examples"
REFERENCE = CASES / "reference"


_WATER = EXAMPLES / "datasets" / "water"
WATER_TRAIN = str(_WATER / "train" / "0")
WATER_VALIDATION = str(_WATER / "validation")


INFERENCE = REFERENCE / "inference"
NIO_SINGLE = str(CASES / "datasets" / "nio")
SYNTHETIC_THREE_TYPE_TABLE = str(CASES / "datasets" / "synthetic_three_type.txt")
