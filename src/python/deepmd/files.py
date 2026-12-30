# SPDX-License-Identifier: LGPL-3.0-or-later
"""File identity checks before opening workflow outputs."""

from collections.abc import (
    Iterable,
)
from pathlib import (
    Path,
)

type FileIdentity = tuple[int, int] | Path


def file_identity(path: str | Path) -> FileIdentity:
    """Identify hard links by inode and future files by their resolved path."""
    path = Path(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        return path.resolve()
    return info.st_dev, info.st_ino


def check_output_paths(
    outputs: Iterable[str | Path], inputs: Iterable[str | Path]
) -> None:
    """Reject outputs that alias another output or an input of this operation.

    Supply physical file paths after resolving model names and data containers.
    Repeated inputs and replacement of independent outputs are allowed.
    """
    targets = {}
    for output in outputs:
        identity = file_identity(output)
        if identity in targets:
            raise ValueError(
                f"Output {output!r} conflicts with output {targets[identity]!r}."
            )
        targets[identity] = output
    for source in inputs:
        identity = file_identity(source)
        if identity in targets:
            raise ValueError(
                f"Output {targets[identity]!r} conflicts with input {source!r}."
            )
