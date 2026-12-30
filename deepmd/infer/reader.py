# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read model records with only the dependencies of their file format."""

from pathlib import (
    Path,
)

from deepmd.pretrained.registry import (
    resolve_model_source,
)

_PORTABLE = (".dp", ".yaml", ".yml")
_ARCHIVES = (".pt2", ".pte")


def resolve_model_path(name: str) -> str:
    """Resolve a registered name, filename or unambiguous deployment prefix."""
    filename = resolve_model_source(name)
    if filename.endswith((*_PORTABLE, *_ARCHIVES, ".pt")) or Path(filename).is_file():
        return filename
    # YAML files can be training configurations with the same stem.
    matches = [
        filename + ext for ext in (".dp", *_ARCHIVES) if Path(filename + ext).is_file()
    ]
    if not matches:
        raise FileNotFoundError(f"No model or exported archive found for {filename!r}.")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous model prefix {filename!r}. Specify a filename from {matches}."
        )
    return matches[0]


def is_portable_model(filename: str) -> bool:
    """Validate the suffix and identify files readable directly with NumPy."""
    if filename.endswith(_PORTABLE):
        return True
    if filename.endswith((".pt", *_ARCHIVES)):
        return False
    raise ValueError(
        f"Unsupported model file {filename!r}. "
        "Expected a .dp, .yaml, .yml, .pt, .pt2 or .pte file."
    )


def read_model(model_file: str) -> dict:
    """Read the weights and model definition of a single prediction head."""
    if is_portable_model(model_file):
        from deepmd.dpmodel.serialization import (
            serialize_from_file,
        )
    else:
        from deepmd.pt_expt.export.serialization import (
            serialize_from_file,
        )
    return serialize_from_file(model_file)
