# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input contracts shared by the adaptation APIs and command line."""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
    PureWindowsPath,
)

STRATEGIES = ("frozen_sklearn", "frozen_head", "finetune", "mft")
REGRESSORS = ("rf", "linear", "ridge", "mlp")
POOLING_METHODS = ("mean", "sum", "mean+std", "mean+std+max+min")
_STRUCTURE_FIELDS = frozenset(
    {"coord", "box", "type_map", "real_atom_types", "stru_id"}
)


def validate_pooling(pooling: str) -> None:
    if pooling not in POOLING_METHODS:
        raise ValueError(f"pooling must be one of {POOLING_METHODS}, got {pooling!r}")


def validate_fparam_dim(fparam_dim: int) -> None:
    """Raise ``ValueError`` unless *fparam_dim* is a non-negative int.

    ``0`` means "no fparam conditioning"; any positive value is the width of
    the per-frame ``fparam.npy`` arrays.
    """
    if (
        not isinstance(fparam_dim, int)
        or isinstance(fparam_dim, bool)
        or fparam_dim < 0
    ):
        raise ValueError(f"fparam_dim must be a non-negative int; got {fparam_dim!r}.")


def validate_predictor_path(path: str) -> None:
    """Keep the trusted estimator loader separate from DeePMD model readers."""
    from deepmd.pretrained import (
        MODEL_SUFFIXES,
    )

    if Path(path).suffix.lower() in MODEL_SUFFIXES:
        raise ValueError(
            f"{path!r} uses a DeePMD model extension. "
            "Use a .pth file for the scikit-learn predictor bundle."
        )


def validate_property(property_name: str | None, task_dim: int) -> None:
    """Check the file stem and width of a neural property target."""
    if not isinstance(property_name, str) or not property_name.isidentifier():
        raise ValueError(
            "property_name must be a valid Python identifier "
            f"(no spaces or slashes), got {property_name!r}."
        )
    if not isinstance(task_dim, int) or isinstance(task_dim, bool) or task_dim < 1:
        raise ValueError(f"task_dim must be an int >= 1, got {task_dim!r}.")


def label_name(name: str) -> str:
    """Require one file stem distinct from geometry, types and source row IDs."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or name.endswith(".npy")
        or PureWindowsPath(name).name != name
        or name.casefold() in _STRUCTURE_FIELDS
    ):
        raise ValueError(
            f"Expected a non-structural label name without .npy, got {name!r}."
        )
    return name


def label_key(head: str | dict) -> str:
    """Select the property name before consulting the fitting type."""
    if isinstance(head, str):
        return label_name(head)
    if not isinstance(head, dict):
        raise TypeError(f"head must be str or dict, got {type(head).__name__!r}")
    if "property_name" in head:
        return label_name(head["property_name"])
    kind = head.get("type")
    if kind is None:
        raise ValueError("head dict must contain 'property_name' or 'type'.")
    if kind == "property":
        raise ValueError("head type 'property' requires a 'property_name' key.")
    if kind not in ("dos", "dipole", "polar"):
        raise ValueError(
            f"Unknown dict head type {kind!r}. Use dos, dipole, polar or "
            "a plain label name."
        )
    return kind
