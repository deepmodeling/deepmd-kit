# SPDX-License-Identifier: LGPL-3.0-or-later
"""Supported model files and model name resolution."""

from os import (
    PathLike,
    fspath,
)
from pathlib import (
    Path,
)

from deepmd.pretrained.registry import (
    MODEL_REGISTRY,
)

_PORTABLE = (".dp", ".yaml", ".yml")
TORCH_MODEL_SUFFIXES = (".pt", ".pt2", ".pte")
MODEL_SUFFIXES = (*_PORTABLE, *TORCH_MODEL_SUFFIXES)


def resolve_model_path(
    name: str | PathLike[str], *, suffixes: tuple[str, ...] = MODEL_SUFFIXES
) -> str:
    """Resolve a name or a local prefix among formats accepted by the caller.

    String requests can name a registered model. Path objects identify local
    files or prefixes, including files selected by an earlier lookup. Explicit
    filenames are left to the reader for operation-specific diagnostics.
    """
    if isinstance(name, str):
        alias = name.lower()
        for registered in MODEL_REGISTRY:
            if registered.lower() == alias:
                from deepmd.pretrained.download import (
                    download_model,
                )

                return str(download_model(registered))
    else:
        name = fspath(name)
    if name.endswith(MODEL_SUFFIXES) or Path(name).is_file():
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
    if filename.endswith(TORCH_MODEL_SUFFIXES):
        return False
    raise ValueError(
        f"Unsupported model file {filename!r}. "
        "Expected a .dp, .yaml, .yml, .pt, .pt2 or .pte file."
    )
