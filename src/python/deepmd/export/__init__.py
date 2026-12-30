# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model snapshots, deployment inputs and compiled PyTorch programs."""

from pathlib import (
    Path,
)


def with_default_suffix(output: str, default: str) -> str:
    """Append the format to bare prefixes, including numbered runs such as run.001."""
    suffix = Path(output).suffix
    return output + default if not suffix or suffix[1:].isdecimal() else output


def check_export_path(output: str) -> None:
    """Require a deployment format before modifying the model for export."""
    if not output.endswith((".pt2", ".pte")):
        raise ValueError(f"Expected a .pt2 or .pte output path, got {output!r}.")
