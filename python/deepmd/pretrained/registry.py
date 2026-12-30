# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve registered models, local filenames and unambiguous model prefixes."""

from pathlib import (
    Path,
)
from typing import (
    TypedDict,
)


class ModelSource(TypedDict):
    """A verified checkpoint release with a distinct cache filename."""

    filename: str
    sha256: str
    urls: list[str]


MODEL_REGISTRY: dict[str, ModelSource] = {}

_PORTABLE = (".dp", ".yaml", ".yml")
_TORCH = (".pt", ".pt2", ".pte")
_MODEL_SUFFIXES = (*_PORTABLE, *_TORCH)


def available_model_names() -> list[str]:
    """Return available model names from built-in registry."""
    return sorted(MODEL_REGISTRY)


def resolve_model_path(
    name: str, *, suffixes: tuple[str, ...] = _MODEL_SUFFIXES
) -> str:
    """Resolve a name or a local prefix among formats accepted by the caller.

    Explicit filenames are left to the reader so a missing path or unsupported
    format can be reported in the context of the requested operation.
    """
    alias = name.lower()
    for registered in MODEL_REGISTRY:
        if registered.lower() == alias:
            from deepmd.pretrained.download import (
                download_model,
            )

            return str(download_model(registered))
    if name.endswith(_MODEL_SUFFIXES) or Path(name).is_file():
        return name
    matches = [name + ext for ext in suffixes if Path(name + ext).is_file()]
    if not matches:
        raise FileNotFoundError(
            f"No model found for {name!r} with suffixes {suffixes}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous model prefix {name!r}. Specify a filename from {matches}."
        )
    return matches[0]


def is_portable_model(filename: str) -> bool:
    """Validate the suffix and identify files readable directly with NumPy."""
    if filename.endswith(_PORTABLE):
        return True
    if filename.endswith(_TORCH):
        return False
    raise ValueError(
        f"Unsupported model file {filename!r}. "
        "Expected a .dp, .yaml, .yml, .pt, .pt2 or .pte file."
    )
