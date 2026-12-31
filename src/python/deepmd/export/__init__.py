# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model snapshots, deployment inputs and compiled PyTorch programs."""

from pathlib import (
    Path,
)


def with_default_suffix(output: str, default: str) -> str:
    """Append the format to bare prefixes, including numbered runs such as run.001."""
    suffix = Path(output).suffix
    return output + default if not suffix or suffix[1:].isdecimal() else output


def resolve_export_path(output: str) -> str:
    """Select a compiled package unless an exported program is requested."""
    path = with_default_suffix(output, ".pt2")
    if not path.endswith((".pt2", ".pte")):
        raise ValueError(f"Expected a .pte or .pt2 output path, got {output!r}.")
    return path
