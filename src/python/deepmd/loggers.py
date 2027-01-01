# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-scoped diagnostics and log file reservations."""

import logging
import os
import shutil
import sys
import tempfile
from collections.abc import (
    Iterator,
)
from contextlib import (
    ExitStack,
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from pathlib import (
    Path,
)

from deepmd.files import (
    check_output_paths,
)


class _LogFile(logging.StreamHandler):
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
        self.setFormatter(
            logging.Formatter(
                "[%(asctime)s] DEEPMD %(levelname)-7s %(name)-45s %(message)s"
            )
        )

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


_log_file: ContextVar[_LogFile | None] = ContextVar("log_file", default=None)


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


def _global_rank() -> int | None:
    """Use the process group when available and the launcher during startup."""
    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ["RANK"]) if "RANK" in os.environ else None


@contextmanager
def command_logging(
    level: int,
    log_path: str | Path | None = None,
    *protected_paths: str | Path | None,
) -> Iterator[None]:
    """Report command diagnostics to stderr and optionally a checked file.

    Parameters
    ----------
    level : int
        Standard Python logging level.
    log_path : str or Path or None, optional
        File written by the global chief. Distributed runs append to the file.
    *protected_paths : str or Path or None
        Inputs known at command startup. Operations check the reserved log
        against the remaining inputs and outputs as they become known.
    """
    rank = _global_rank()
    logger = logging.getLogger("deepmd")
    with ExitStack() as resources:
        resources.callback(logger.setLevel, logger.level)
        resources.callback(setattr, logger, "propagate", logger.propagate)
        logger.setLevel(level)
        logger.propagate = False

        console = logging.StreamHandler()
        prefix = "" if rank is None else f"[rank={rank}] "
        console.setFormatter(
            logging.Formatter(
                f"[%(asctime)s] DEEPMD %(levelname)-7s {prefix}%(message)s"
            )
        )
        if rank:
            # Ordinary summaries belong to rank zero. Compilation progress
            # and local diagnostics identify the process that produced them.
            console.addFilter(
                lambda record: (
                    record.levelno != logging.INFO
                    or getattr(record, "rank_scope", None) == "all"
                )
            )
        handlers = [console]
        file = None
        if log_path is not None and not rank:
            file = _LogFile(Path(log_path), append=rank is not None)
            handlers.append(file)
        for handler in handlers:
            handler.setLevel(level)
            logger.addHandler(handler)
            resources.callback(handler.close)
            resources.callback(logger.removeHandler, handler)
        resources.callback(_log_file.reset, _log_file.set(file))
        if file is not None and protected_paths:
            check_output_paths(
                log_destinations(),
                (path for path in protected_paths if path is not None),
            )
        yield
        if file is not None:
            file.activate()
