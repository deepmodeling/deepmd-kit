# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stage and publish files and datasets on their destination filesystem."""

import os
import shutil
import tempfile
import warnings
from collections.abc import (
    Iterator,
    Mapping,
)
from contextlib import (
    ExitStack,
    contextmanager,
)
from pathlib import (
    Path,
)
from typing import (
    BinaryIO,
)


def _restore_length(descriptor: int, size: int, path: Path) -> None:
    """Retain the intact prefix separately if truncating the open file fails."""
    try:
        os.ftruncate(descriptor, size)
    except OSError as error:
        # Only the exceptional recovery path copies historical rows. Read from
        # the same descriptor even when the file's directory entry has changed.
        os.lseek(descriptor, 0, os.SEEK_SET)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".backup-", delete=False
        ) as backup:
            remaining = size
            while remaining:
                chunk = os.read(descriptor, min(remaining, 1024 * 1024))
                if not chunk:
                    raise OSError(
                        f"Cannot recover {size} original bytes of {path}."
                    ) from error
                backup.write(chunk)
                remaining -= len(chunk)
        raise OSError(
            f"Cannot restore {path} to {size} bytes. Original saved in {backup.name}."
        ) from error


@contextmanager
def append_file(path: Path) -> Iterator[BinaryIO]:
    """Append to a single-writer file, rolling back write and close failures."""
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent.resolve()) as directory:
            staged = Path(directory) / path.name
            with staged.open("wb") as stream:
                yield stream
            staged.replace(path)
        return
    if not path.is_file():
        raise ValueError(f"Expected a regular output file, got {path}.")
    with ExitStack() as handles, ExitStack() as rollback:
        with path.open("a+b") as stream:
            # The name can refer to a different file by the time close fails.
            descriptor = os.dup(stream.fileno())
            handles.callback(os.close, descriptor)
            size = os.fstat(descriptor).st_size
            rollback.callback(_restore_length, descriptor, size, path)
            yield stream
        rollback.pop_all()


def publish_dataset(entries: Mapping[Path, Path | None], parent: Path) -> None:
    """Install prepared dataset entries by rename on the same filesystem.

    Keys are destinations. A missing replacement retires an obsolete set.
    Backups stay outside the staging area so a failed rollback preserves
    the original data.
    """
    backup = Path(tempfile.mkdtemp(dir=parent.resolve(), prefix=".backup-"))
    try:
        with ExitStack() as restore:
            for index, (target, staged) in enumerate(entries.items()):
                if os.path.lexists(target):
                    original = target.rename(backup / str(index))
                    restore.callback(original.rename, target)
                if staged is not None:
                    staged.rename(target)
                    restore.callback(target.rename, staged)
            restore.pop_all()
    except BaseException:
        if not any(backup.iterdir()):
            backup.rmdir()
        raise
    # Once committed, the backup can already be partly removed. Report
    # any remaining entries without rolling back the complete dataset.
    try:
        shutil.rmtree(backup)
    except OSError as exc:
        warnings.warn(
            f"Dataset published but unable to clean up {backup}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )


@contextmanager
def staged_file_path(
    destination: str | Path, *, filename: str | None = None
) -> Iterator[str]:
    """Publish a file atomically after all writers have closed it.

    Staging in the destination directory keeps the rename on one filesystem.
    Archive writers can specify a fixed filename when the format derives
    internal entry names from the path.
    """
    target = Path(destination)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / (filename or target.name)
        yield str(staged)
        staged.replace(target)


@contextmanager
def staged_directory(destination: Path) -> Iterator[Path]:
    """Build a complete dataset beside the destination before replacing it."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "dataset.partial"
        yield staged
        publish_dataset({destination: staged}, destination.parent)
