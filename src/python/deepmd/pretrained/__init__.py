# SPDX-License-Identifier: LGPL-3.0-or-later
"""Local model files and explicit pretrained weight downloads."""

from os import (
    PathLike,
    fspath,
)
from pathlib import (
    Path,
)

MODEL_SUFFIXES = (".pt", ".pt2", ".pte")


def resolve_model_path(
    name: str | PathLike[str], *, suffixes: tuple[str, ...] = MODEL_SUFFIXES
) -> str:
    """Resolve a local filename or unique prefix within the accepted formats.

    A registered name never initiates a download. Readers validate the contents
    of explicit files and prefix matches alike.
    """
    name = fspath(name)
    if name.endswith(suffixes):
        return name
    if name.endswith(MODEL_SUFFIXES) or Path(name).is_file():
        raise ValueError(
            f"Unsupported model file {name!r}. Expected {', '.join(suffixes)}."
        )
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
