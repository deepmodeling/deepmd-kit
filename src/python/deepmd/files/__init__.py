# SPDX-License-Identifier: LGPL-3.0-or-later
"""File identity and publication of files and complete datasets."""

import errno
import io
import os
import shutil
import stat
import tempfile
import warnings
from collections.abc import (
    Iterable,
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
    Self,
)

type FileIdentity = tuple[int, int] | tuple[int, int, str]


def case_sensitive(directory: Path) -> bool:
    """Check name lookup in the target directory without creating a probe file.

    A missing or empty directory inherits the nearest observable parent rule.
    The probe uses a directory entry, so a mount point's own spelling on its
    parent volume does not determine the rule inside the mounted filesystem.
    """
    directory = directory.absolute()
    for parent in (directory, *directory.parents):
        if not parent.is_dir():
            continue
        if "PC_CASE_SENSITIVE" in getattr(os, "pathconf_names", {}):
            try:
                value = os.pathconf(parent, "PC_CASE_SENSITIVE")
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
                    raise
            else:
                if value != -1:
                    return bool(value)
        try:
            listing = os.scandir(parent)
        except PermissionError:
            continue
        with listing:
            for entry in listing:
                alternate = entry.name.swapcase()
                if alternate == entry.name:
                    continue
                try:
                    other = (parent / alternate).lstat()
                except FileNotFoundError:
                    return True
                except OSError as error:
                    if error.errno != errno.ENAMETOOLONG:
                        raise
                    continue
                # Two distinct spellings can also be hard links. A separate
                # entry would follow the first name with a change of case.
                return not os.path.samestat(
                    entry.stat(follow_symlinks=False), other
                ) or (
                    other.st_nlink > 1
                    and not stat.S_ISDIR(other.st_mode)
                    and any(e.name == alternate for e in listing)
                )
    return True


def file_identity(path: str | Path) -> FileIdentity:
    """Identify existing files by inode and future names by their nearest parent."""
    path = Path(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        # Recursive directory creation can make "missing/.." lead to an
        # existing file, including a hard link under a different name.
        resolved = path.resolve()
        for parent in (resolved, *resolved.parents):
            try:
                info = parent.stat()
            except FileNotFoundError:
                continue
            if parent == resolved:
                break
            name = str(resolved.relative_to(parent))
            if not case_sensitive(parent):
                name = name.casefold()
            return info.st_dev, info.st_ino, name
        else:
            raise
    return info.st_dev, info.st_ino


class InputFile:
    """Preserve a loaded input across directory changes and file replacement."""

    def __init__(
        self, path: str | Path | None, *, descriptor: int | None = None
    ) -> None:
        self.entry = Path(path).absolute() if path is not None else None
        self.path = self.entry.resolve() if self.entry is not None else None
        if descriptor is None:
            if self.path is None:
                raise ValueError("An input requires a path or an open descriptor.")
            self.identity = file_identity(self.path)
            return

        info = os.fstat(descriptor)
        self.identity = (info.st_dev, info.st_ino)
        # A borrowed stream may predate rotation of the caller's link. On
        # Linux its descriptor also records the opened file's physical name.
        try:
            opened = Path(f"/proc/self/fd/{descriptor}").readlink()
        except (FileNotFoundError, PermissionError):
            return
        if opened.is_absolute() and file_identity(opened) == self.identity:
            self.path = opened

    @classmethod
    def from_stream(cls, stream: BinaryIO) -> Self | None:
        """Identify an open input without reopening its name or taking ownership."""
        try:
            descriptor = stream.fileno()
        except (AttributeError, io.UnsupportedOperation):
            return None
        name = getattr(stream, "name", None)
        return cls(
            name if isinstance(name, (str, Path)) else None, descriptor=descriptor
        )

    def identities(self) -> Iterator[FileIdentity]:
        """Yield the opened object and current occupants of its known names."""
        yield self.identity
        if self.entry is not None:
            yield file_identity(self.entry)
        if self.path is not None and self.path != self.entry:
            yield file_identity(self.path)


def check_output_paths(
    outputs: Iterable[str | Path], inputs: Iterable[str | Path | InputFile]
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
        if isinstance(source, InputFile):
            identities = source.identities()
            label = source.entry or source.path or source.identity
        else:
            identities = (file_identity(source),)
            label = source
        for identity in identities:
            if identity in targets:
                raise ValueError(
                    f"Output {targets[identity]!r} conflicts with input {label!r}."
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


def check_directory_inputs(
    outputs: Iterable[Path], inputs: Iterable[str | Path]
) -> None:
    """Protect input paths, including intermediate links, from directory replacement."""

    def is_link(info: os.stat_result) -> bool:
        return stat.S_ISLNK(info.st_mode) or (
            os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
        )

    directories = {}
    for target in outputs:
        if os.path.lexists(target):
            if is_link(target.lstat()):
                raise ValueError(f"Output directory must not be a link: {target}")
            directories[file_identity(target)] = target
    if not directories:
        return

    checked: set[Path] = set()
    for source in map(Path, inputs):
        absolute = source.absolute()
        # Ordinary siblings share the same route to their directory. A file
        # link can introduce further directories and must be traced to its end.
        if stat.S_ISREG(absolute.lstat().st_mode):
            absolute = absolute.parent
        if absolute in checked:
            continue
        checked.add(absolute)
        # Reject loops before walking individual links. The final path alone
        # cannot identify an intermediate link inside a directory being replaced.
        absolute.resolve(strict=True)
        current = Path(absolute.anchor)
        pending = list(reversed(absolute.parts[1:]))
        while pending:
            part = pending.pop()
            current = current.parent if part == ".." else current / part
            if output := directories.get(file_identity(current)):
                raise ValueError(
                    f"Paths overlap. Cannot replace {output} containing input {source}."
                )
            info = current.lstat()
            if is_link(info):
                target = current.readlink()
                current = (
                    Path(target.anchor) if target.is_absolute() else current.parent
                )
                pending.extend(
                    reversed(target.parts[1:] if target.is_absolute() else target.parts)
                )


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
