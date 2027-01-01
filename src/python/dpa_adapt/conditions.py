# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validation of measured frame conditions used by a regression pipeline."""

import numpy as np

from deepmd.numeric import (
    is_real_dtype,
)


class DPAConditionError(Exception):
    """Raised when measured frame conditions are missing or invalid."""


def check_condition_values(values: np.ndarray, name: str) -> None:
    """Require observed scalar conditions before scaling or regression."""
    if not is_real_dtype(values.dtype) or not np.isfinite(values).all():
        raise DPAConditionError(f"Expected finite real values for {name}.")
