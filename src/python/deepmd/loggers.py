# SPDX-License-Identifier: LGPL-3.0-or-later
"""Package logging, rank selection and worker configuration."""

from __future__ import (
    annotations,
)

import logging
import os
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

__all__ = ["WorkerLogConfig", "is_node_main_process", "set_log_handles"]

_FILE = logging.Formatter(
    "[%(asctime)s] DEEPMD %(levelname)-7s %(name)-45s %(message)s"
)
_CONSOLE = logging.Formatter("[%(asctime)s] DEEPMD %(levelname)-7s %(message)s")
_MPI_FILE = logging.Formatter(
    "[%(asctime)s] DEEPMD rank:%(rank)-2s %(levelname)-7s %(name)-45s %(message)s"
)
_MPI_CONSOLE = logging.Formatter(
    "[%(asctime)s] DEEPMD rank:%(rank)-2s %(levelname)-7s %(message)s"
)
_DISTRIBUTED_CONSOLE = logging.Formatter(
    "[%(asctime)s] DEEPMD %(levelname)-7s %(rank_prefix)s%(message)s"
)


def _rank_scope(record: logging.LogRecord) -> str:
    """Resolve a record's scope while retaining errors from every rank."""
    if record.levelno >= logging.ERROR:
        return "all"
    scope = getattr(record, "rank_scope", None)
    if scope is None:
        scope = "node" if logging.INFO <= record.levelno < logging.WARNING else "all"
    return scope


def is_node_main_process(rank: int | None = None) -> bool:
    """Return whether this rank reports node-level summaries.

    Parameters
    ----------
    rank : int or None, optional
        Global rank supplied by the caller. Launchers without ``LOCAL_RANK``
        retain global-chief reporting instead of guessing the node layout.
        If omitted, ``RANK`` is used, defaulting to zero outside a launcher.

    Returns
    -------
    bool
        Whether the local rank, or the supplied global rank, is zero.

    Notes
    -----
    This predicate only controls reporting. Checkpoint ownership and
    participation in distributed operations depend on the global rank.
    Configured rank metadata takes precedence over the environment so spawned
    workers use the context captured from their owning training process.
    """
    for handler in logging.getLogger("deepmd").handlers:
        for log_filter in handler.filters:
            if isinstance(log_filter, _DistributedLogFilter):
                return log_filter.context.is_node_main
    return _DistributedLogContext.from_environment(rank).is_node_main


@dataclass(frozen=True)
class _DistributedLogContext:
    """Launcher-provided process identity, available before communication starts."""

    rank: int
    local_rank: int | None

    @classmethod
    def from_environment(cls, rank: int | None = None) -> _DistributedLogContext:
        """Read torchrun-compatible rank metadata without importing Torch."""
        local_rank = os.environ.get("LOCAL_RANK")
        return cls(
            rank=int(os.environ.get("RANK", "0")) if rank is None else rank,
            local_rank=int(local_rank) if local_rank is not None else None,
        )

    @property
    def is_node_main(self) -> bool:
        return (self.rank if self.local_rank is None else self.local_rank) == 0

    def allows(self, scope: str) -> bool:
        """Select console records for the requested scope."""
        if scope == "all":
            return True
        if scope == "global":
            return self.rank == 0
        if scope == "node":
            return self.is_node_main
        raise ValueError(
            f"Unknown logging rank_scope {scope!r}; expected 'node', 'global', or 'all'."
        )


class _DistributedLogFilter(logging.Filter):
    """Label per-rank events and optionally select console records by scope."""

    def __init__(self, context: _DistributedLogContext, *, filter_ranks: bool) -> None:
        super().__init__()
        self.context = context
        self.filter_ranks = filter_ranks

    def filter(self, record: logging.LogRecord) -> bool:
        scope = _rank_scope(record)
        record.rank = self.context.rank
        record.rank_prefix = f"[rank={self.context.rank}] " if scope == "all" else ""
        return not self.filter_ranks or self.context.allows(scope)


class _MPIRankFilter(logging.Filter):
    """Attach the MPI rank and optionally restrict output to the master."""

    def __init__(self, rank: int, *, master_only: bool = False) -> None:
        super().__init__()
        self.rank = rank
        self.master_only = master_only

    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = self.rank
        return not self.master_only or self.rank == 0


class _MPIHandler(logging.Handler):
    """Write one complete UTF-8 record per atomic MPI shared-file write."""

    def __init__(self, filename: Path, level: int) -> None:
        from mpi4py import (
            MPI,
        )

        super().__init__(level)
        self.setFormatter(_MPI_FILE)
        self.addFilter(_MPIRankFilter(MPI.COMM_WORLD.Get_rank()))
        self.file = MPI.File.Open(
            MPI.COMM_WORLD,
            str(filename),
            MPI.MODE_WRONLY | MPI.MODE_CREATE | MPI.MODE_APPEND,
        )
        self.file.Set_atomicity(True)

    def emit(self, record: logging.LogRecord) -> None:
        message = self.format(record) + "\n"
        self.file.Write_shared(message.encode("utf-8"))

    def close(self) -> None:
        """Release the collectively opened file once on each rank."""
        if self.file:
            self.file.Close()
        super().close()


def _replace_handlers(level: int, handlers: list[logging.Handler]) -> None:
    """Install local handlers without closing collective MPI file handles."""
    root_log = logging.getLogger("deepmd")
    root_log.propagate = False
    root_log.setLevel(level)
    for handler in root_log.handlers[:]:
        root_log.removeHandler(handler)
        # MPI file handles have collective lifetimes. Reconfiguration replaces
        # their local registration without entering an MPI close operation.
        if not isinstance(handler, _MPIHandler):
            handler.close()
    for handler in handlers:
        root_log.addHandler(handler)


@dataclass(frozen=True)
class _LogHandlerConfig:
    """DeePMD handler policy without formatter, filter, or stream objects."""

    level: int
    filename: str | None = None
    context: _DistributedLogContext | None = None
    mpi_rank: int | None = None
    mpi_master: bool = False

    def create_handler(self, *, mode: str = "a") -> logging.Handler:
        """Construct a local handler from its rank and destination policy."""
        handler = (
            logging.FileHandler(self.filename, mode=mode)
            if self.filename is not None
            else logging.StreamHandler()
        )
        console = self.filename is None
        formatter = _CONSOLE if console else _FILE
        if self.context is not None:
            handler.addFilter(_DistributedLogFilter(self.context, filter_ranks=console))
            if console:
                formatter = _DISTRIBUTED_CONSOLE
        elif self.mpi_rank is not None and console:
            handler.addFilter(
                _MPIRankFilter(self.mpi_rank, master_only=self.mpi_master)
            )
            if not self.mpi_master:
                formatter = _MPI_CONSOLE
        handler.setLevel(self.level)
        handler.setFormatter(formatter)
        # Runtime logging integrations may attach non-serializable objects.
        handler._deepmd_log_config = self
        return handler


@dataclass(frozen=True)
class WorkerLogConfig:
    """Serializable DeePMD logging configuration for process-pool workers.

    Workers retain the parent's console selection, process-rank context,
    and DeePMD file destinations. File streams reopen in append mode. External
    logging integrations remain in the parent process, as do MPI-IO handlers
    whose collective file operations cannot involve an independent worker.
    """

    level: int
    handlers: tuple[_LogHandlerConfig, ...]

    @classmethod
    def capture(cls) -> WorkerLogConfig:
        """Capture configured handlers, or the effective level before CLI setup."""
        root_log = logging.getLogger("deepmd")
        configs = []
        for handler in root_log.handlers:
            config = getattr(handler, "_deepmd_log_config", None)
            if isinstance(config, _LogHandlerConfig):
                configs.append(replace(config, level=handler.level))
        return cls(
            level=root_log.getEffectiveLevel(),
            handlers=tuple(configs),
        )

    def configure(self) -> None:
        """Install the parent's local logging policy in a worker process."""
        if not self.handlers:
            set_log_handles(self.level)
            return
        _replace_handlers(
            self.level, [handler.create_handler() for handler in self.handlers]
        )


def set_log_handles(
    level: int, log_path: Path | None = None, mpi_log: str | None = None
) -> None:
    """Configure console and optional file logging for the package.

    Parameters
    ----------
    level : int
        Standard Python logging level.
    log_path : Path or None, optional
        Log file path. Missing parent directories are created. Under a
        torchrun-compatible launcher each rank writes its own records to
        ``<stem>.rank<rank><suffix>``.
    mpi_log : str or None, optional
        Explicit MPI logging overrides launcher-based filtering. ``master``
        limits console and file output to rank zero. ``collect`` appends all
        ranks to one shared file. ``workers`` writes one file per rank.
        Both multi-rank modes label console records with the MPI rank.

    Raises
    ------
    RuntimeError
        If MPI logging is requested without ``mpi4py``.

    Notes
    -----
    When ``RANK`` is present and MPI logging is not requested, console INFO
    records default to ``LOCAL_RANK == 0``. DEBUG and WARNING records default
    to every rank. ``extra={"rank_scope": "node" | "global" | "all"}``
    overrides this selection; ERROR records and higher always pass. Without
    ``LOCAL_RANK``, node scope falls back to global rank zero. File handlers
    retain all emitted records at the selected level. Native stderr output
    and Python warnings are not redirected or suppressed.

    Console records emitted by every rank carry a compact ``[rank=N]`` label.
    Node and global summaries keep the single-process format. Per-rank files
    identify their owner by filename and keep the standard file format.

    Logging levels follow the standard Python logging values.
    """
    if level <= logging.DEBUG:
        os.environ["KMP_WARNINGS"] = "FALSE"

    rank = context = None
    if mpi_log:
        try:
            from mpi4py import (
                MPI,
            )
        except ImportError as e:
            raise RuntimeError("MPI logging requires mpi4py.") from e
        rank = MPI.COMM_WORLD.Get_rank()
    elif "RANK" in os.environ:
        context = _DistributedLogContext.from_environment()

    config = _LogHandlerConfig(
        level=level,
        context=context,
        mpi_rank=rank,
        mpi_master=mpi_log == "master",
    )
    handlers = [config.create_handler()]
    if log_path is not None:
        log_path.parent.mkdir(exist_ok=True, parents=True)
        if mpi_log == "collect":
            handlers.append(_MPIHandler(log_path, level))
        elif not config.mpi_master or rank == 0:
            if mpi_log == "workers":
                log_path = (
                    log_path.with_name(f"{log_path.stem}_{rank}{log_path.suffix}")
                    if log_path.suffix
                    else log_path.with_suffix(f".{rank}")
                )
            elif context is not None:
                log_path = log_path.with_name(
                    f"{log_path.stem}.rank{context.rank}{log_path.suffix}"
                )
            file_config = replace(config, filename=str(log_path.absolute()))
            handlers.append(
                file_config.create_handler(mode="a" if context is not None else "w")
            )

    _replace_handlers(level, handlers)
