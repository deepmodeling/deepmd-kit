# SPDX-License-Identifier: LGPL-3.0-or-later
"""Defer file output until the operation has checked its destinations."""

import logging
import os
import shutil
import tempfile
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from pathlib import (
    Path,
)


class LogFile(logging.StreamHandler):
    """Spool formatted records until the operation confirms its output paths."""

    def __init__(self, path: Path, *, append: bool) -> None:
        # Resolve the directory before collapsing ".." across symbolic links.
        self.path = path.parent.resolve() / path.name
        self.append = append
        try:
            self.original = self.path.stat()
        except FileNotFoundError:
            self.original = None
        self.pending = tempfile.SpooledTemporaryFile(
            max_size=1 << 20, mode="w+", encoding="utf-8", newline=""
        )
        super().__init__(self.pending)

    def activate(self) -> None:
        """Publish the startup records once and continue on the checked file."""
        if self.stream is not self.pending:
            return
        self.path.parent.mkdir(exist_ok=True, parents=True)
        # A log activated after the calculation can have a different occupant
        # than the one checked against the inputs. Never truncate on open.
        if self.original is None:
            stream = self.path.open("x", encoding="utf-8")
        else:
            stream = self.path.open("a", encoding="utf-8")
            if not os.path.samestat(self.original, os.fstat(stream.fileno())):
                stream.close()
                raise ValueError(f"Log destination changed after checks: {self.path}")
        self.setStream(stream)
        if not self.append:
            stream.truncate(0)
        self.pending.seek(0)
        shutil.copyfileobj(self.pending, self.stream)
        self.flush()
        self.pending.close()

    def close(self) -> None:
        try:
            self.stream.close()
        finally:
            self.pending.close()
            super().close()


_log_file: ContextVar[LogFile | None] = ContextVar("log_file", default=None)


def log_destinations(*, pending: bool = True) -> list[Path]:
    """Include the current command's log in checks for conflicting outputs."""
    file = _log_file.get()
    if file is None or (not pending and file.stream is file.pending):
        return []
    if file.path.is_dir():
        raise IsADirectoryError(f"Expected a log file, got {file.path}")
    return [file.path]


def activate_file_logging() -> None:
    """Start live training diagnostics after checking the complete run layout."""
    if file := _log_file.get():
        file.activate()


@contextmanager
def reserve_log(file: LogFile | None) -> Iterator[None]:
    """Expose the destination to input checks during the current command."""
    token = _log_file.set(file)
    try:
        yield
        activate_file_logging()
    finally:
        _log_file.reset(token)
