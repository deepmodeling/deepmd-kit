# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input contracts shared by the adaptation APIs and command line."""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
)

POOLING_METHODS = ("mean", "sum", "mean+std", "mean+std+max+min")


def validate_pooling(pooling: str) -> None:
    if pooling not in POOLING_METHODS:
        raise ValueError(f"pooling must be one of {POOLING_METHODS}, got {pooling!r}")


def validate_fparam_dim(fparam_dim: int) -> None:
    """Raise ``ValueError`` unless *fparam_dim* is a non-negative int.

    ``0`` means "no fparam conditioning"; any positive value is the width of
    the per-frame ``fparam.npy`` arrays.
    """
    if not isinstance(fparam_dim, int) or fparam_dim < 0:
        raise ValueError(f"fparam_dim must be a non-negative int; got {fparam_dim!r}.")


def validate_predictor_path(path: str) -> None:
    """Keep the trusted estimator loader separate from DeePMD model readers."""
    if Path(path).suffix.lower() in {".pt", ".pt2", ".pte", ".dp", ".yaml", ".yml"}:
        raise ValueError(
            f"{path!r} uses a DeePMD model extension. "
            "Use a .pth file for the scikit-learn predictor bundle."
        )
