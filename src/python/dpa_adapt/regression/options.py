# SPDX-License-Identifier: LGPL-3.0-or-later
"""Estimator choices and trusted predictor file names."""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
)

REGRESSORS = ("rf", "ridge", "mlp")


def validate_predictor_path(path: str | Path) -> None:
    """Keep trusted estimator bundles separate from DeePMD model readers."""
    if Path(path).suffix != ".pth":
        raise ValueError(f"Expected a .pth predictor bundle, got {path!r}.")
