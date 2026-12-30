# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source fixtures, shared examples and build-owned deployment artifacts."""

import os
from pathlib import (
    Path,
)

CASES = Path(__file__).resolve().parent
REPO_ROOT = CASES.parents[1]
EXAMPLES = REPO_ROOT / "examples"
DATA = CASES / "data"
REFERENCE = CASES / "reference"
DEPLOYMENT_INPUTS = CASES / "deployment" / "inputs"
DEPLOYMENT_EXPECTED = CASES / "deployment" / "expected"

_WATER = EXAMPLES / "datasets" / "water"
WATER_TRAIN = str(_WATER / "train" / "0")
WATER_VALIDATION = str(_WATER / "validation")
WATER_DATA = str(DATA / "water" / "data_0")
WATER_SINGLE = str(DATA / "water" / "single")
WATER_TABLE = str(DATA / "water" / "zbl_tab_potential" / "H2O_tab_potential.txt")
NIO_SINGLE = str(DATA / "NiO" / "single")


def model_dir(*, create: bool = False) -> Path:
    """Locate the build's model directory, creating it only for generators."""
    directory = Path(os.environ["DEEPMD_TEST_MODEL_DIR"]).resolve()
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory
