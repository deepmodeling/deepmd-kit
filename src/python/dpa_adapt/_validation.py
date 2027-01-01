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
REGRESSORS = ("rf", "ridge", "mlp")
POOLING_METHODS = ("mean", "sum", "mean+std", "mean+std+max+min")
_STRUCTURE_FIELDS = frozenset(
    {
        "coord",
        "box",
        "type_map",
        "real_atom_types",
        "stru_id",
        "numb_copy",
        "frame_mask",
        "grid",
        "orig",
        "atom_types",
        "atype",
        "atom_names",
        "atom_numbs",
        "coords",
        "cells",
        "real_atom_names",
        "nopbc",
    }
)
_CONDITION_FIELDS = frozenset({"fparam", "aparam", "charge_spin", "spin", "spins"})
_RESERVED_LABEL_FIELDS = _STRUCTURE_FIELDS | _CONDITION_FIELDS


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


def resolve_pretrained(path: str | Path) -> str:
    """Resolve a local path or prefix to a source checkpoint."""
    from deepmd.pretrained import (
        resolve_model_path,
    )

    source = resolve_model_path(path, suffixes=(".pt",))
    if not source.endswith(".pt"):
        raise ValueError(f"Expected a .pt checkpoint, got {source!r}.")
    return source


def validate_predictor_path(path: str | Path) -> None:
    """Keep trusted estimator bundles separate from DeePMD model readers."""
    if Path(path).suffix != ".pth":
        raise ValueError(f"Expected a .pth predictor bundle, got {path!r}.")


def _reserved_label(name: str) -> bool:
    key = name.casefold()
    return key in _RESERVED_LABEL_FIELDS or key.startswith("find_")


def validate_property(property_name: str | None, task_dim: int) -> None:
    """Check the file stem and width of a neural property target."""
    if not isinstance(property_name, str) or not property_name.isidentifier():
        raise ValueError(
            "property_name must be a valid Python identifier "
            f"(no spaces or slashes), got {property_name!r}."
        )
    if _reserved_label(property_name):
        raise ValueError(
            f"property_name {property_name!r} conflicts with a reserved "
            "structure, condition or observation column."
        )
    if not isinstance(task_dim, int) or isinstance(task_dim, bool) or task_dim < 1:
        raise ValueError(f"task_dim must be an int >= 1, got {task_dim!r}.")


def label_name(name: str) -> str:
    """Require one file stem distinct from geometry, types, conditions and source row IDs."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or name.casefold().endswith(".npy")
        or PureWindowsPath(name).name != name
        or _reserved_label(name)
    ):
        raise ValueError(
            f"Expected a non-structural, non-condition label name without .npy, got {name!r}."
        )
    return name


def check_target_conditions(
    target_key: str | list[str] | None,
    selected_conditions: frozenset[str] | set[str],
) -> None:
    """Reject targets that also serve as selected model or regressor conditions."""
    if target_key is None or not selected_conditions:
        return
    keys = [target_key] if isinstance(target_key, str) else target_key
    selected = {name.casefold() for name in selected_conditions}
    for key in keys:
        if isinstance(key, str) and key.casefold() in selected:
            raise ValueError(
                f"Target {key!r} cannot also serve as a selected model condition."
            )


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
    return "polarizability" if kind == "polar" else kind
