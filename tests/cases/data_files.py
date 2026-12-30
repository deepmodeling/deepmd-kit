# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared training datasets and tabulated potential for the model tests."""

from .paths import (
    CASES,
    EXAMPLES,
)

_DATA = CASES / "data"
_WATER = EXAMPLES / "datasets" / "water"
WATER_DATA = str(_DATA / "water" / "data_0")
WATER_TRAIN = str(_WATER / "train" / "0")
WATER_VALIDATION = str(_WATER / "validation")
WATER_SINGLE = str(_DATA / "water" / "single")
WATER_TABLE = str(_DATA / "water" / "zbl_tab_potential" / "H2O_tab_potential.txt")
NIO_SINGLE = str(_DATA / "NiO" / "single")
