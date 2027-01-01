# SPDX-License-Identifier: LGPL-3.0-or-later
"""Package logging, rank selection and worker configuration."""

from __future__ import (
    annotations,
)

import atexit
import logging
import os
import shutil
import tempfile
from dataclasses import (
    dataclass,
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.files import (
    check_output_paths,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )
    from contextlib import (
        ExitStack,
    )

__all__ = [
    "WorkerLogConfig",
    "activate_file_logging",
    "is_node_main_process",
    "log_destinations",
    "set_log_handles",
    "validate_training_ranks",
]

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
    for config in WorkerLogConfig.capture().handlers:
        if config.context is not None:
            return config.context.is_node_main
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
    """Append complete UTF-8 records through atomic MPI shared-file writes."""

    def __init__(self, filename: Path, level: int, owner: ExitStack | None) -> None:
        from mpi4py import (
            MPI,
        )

        super().__init__(level)
        self.setFormatter(_MPI_FILE)
        self.addFilter(_MPIRankFilter(MPI.COMM_WORLD.Get_rank()))
        self.path = filename
        self.pid = os.getpid()
        self.file = MPI.File.Open(
            MPI.COMM_WORLD,
            str(filename),
            MPI.MODE_WRONLY | MPI.MODE_CREATE | MPI.MODE_APPEND,
        )
        # A local logger reset must not enter a collective close. The workflow
        # owns the handle until all ranks leave it, even after reconfiguration.
        if owner is None:
            atexit.register(self.close)
        else:
            owner.callback(self.close)
        self.file.Set_atomicity(True)

    def emit(self, record: logging.LogRecord) -> None:
        self.write(self.format(record) + "\n")

    def write(self, text: str) -> None:
        """Append a complete record or startup block atomically."""
        self.file.Write_shared(text.encode("utf-8"))

    def close(self) -> None:
        """Release the collectively opened file once on each rank."""
        if getattr(self, "file", None) is not None and self.pid == os.getpid():
            logging.getLogger("deepmd").removeHandler(self)
            self.file.Close()
            self.file = None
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
    mpi_size: int | None = None
    mpi_master: bool = False

    def create_handler(self, *, mode: str = "a") -> logging.StreamHandler:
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


def validate_training_ranks(rank: int, world_size: int) -> None:
    """Require explicit MPI log routing to agree with the training process group."""
    for handler in WorkerLogConfig.capture().handlers:
        if handler.mpi_rank is None:
            continue
        if (handler.mpi_rank, handler.mpi_size) != (rank, world_size):
            raise RuntimeError(
                f"MPI logging rank {handler.mpi_rank} of {handler.mpi_size} differs "
                f"from training rank {rank} of {world_size}. Start distributed "
                "training with torchrun. --mpi-log only controls logging."
            )


class _PendingFileLog(logging.Handler):
    """Reserve a log until data-dependent outputs have been validated."""

    def __init__(
        self,
        path: Path,
        config: _LogHandlerConfig,
        mpi_log: str | None,
        world_size: int,
        startup: ExitStack | None,
    ) -> None:
        super().__init__(config.level)
        # FileHandler collapses ".." lexically. Resolve the directory first
        # so links and rank-specific names refer to the checked destinations.
        self.path = path.parent.resolve() / path.name
        self.config = config
        self.mpi_log = mpi_log
        self.world_size = world_size
        self.startup = startup
        self.setFormatter(_MPI_FILE if mpi_log == "collect" else _FILE)
        self.records: tempfile.SpooledTemporaryFile[str] | None = None

    def destination(self, rank: int | None = None) -> Path:
        path = self.path
        if self.mpi_log == "workers":
            rank = self.config.mpi_rank if rank is None else rank
            return (
                path.with_name(f"{path.stem}_{rank}{path.suffix}")
                if path.suffix
                else path.with_suffix(f".{rank}")
            )
        if self.config.context is not None:
            rank = self.config.context.rank if rank is None else rank
            return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")
        return path

    def destinations(self) -> list[Path]:
        """Check all ranks together before any rank opens its file."""
        if self.world_size > 1 and (
            self.config.context is not None or self.mpi_log == "workers"
        ):
            paths = [self.destination(rank) for rank in range(self.world_size)]
        else:
            paths = [self.destination()]
        for path in paths:
            if path.is_dir():
                raise IsADirectoryError(f"Expected a log file, got {path}")
        return paths

    def emit(self, record: logging.LogRecord) -> None:
        # A large evaluation may resolve its final detail file on the last
        # frame. Spool formatted text without retaining the model arguments.
        if self.records is None:
            self.records = tempfile.SpooledTemporaryFile(
                max_size=1 << 20, mode="w+", encoding="utf-8", newline=""
            )
        self.records.write(self.format(record) + "\n")

    def close(self) -> None:
        if self.records is not None:
            self.records.close()
            self.records = None
        super().close()

    def open(self) -> logging.Handler:
        """Publish the checked log and continue with its live handler."""
        path = self.destination()
        path.parent.mkdir(exist_ok=True, parents=True)
        if self.records is not None:
            self.records.seek(0)
        if self.mpi_log == "collect":
            collective = _MPIHandler(path, self.level, self.startup)
            if self.records is not None:
                collective.write(self.records.read())
            return collective
        config = replace(self.config, filename=str(path))
        handler = config.create_handler(mode="a" if config.context is not None else "w")
        if self.records is not None:
            shutil.copyfileobj(self.records, handler.stream)
            handler.flush()
        return handler


def log_destinations(*, pending: bool = True) -> list[Path]:
    """List active log paths and, by default, all pending rank destinations."""
    paths = [
        Path(config.filename)
        for config in WorkerLogConfig.capture().handlers
        if config.filename is not None
    ]
    for handler in logging.getLogger("deepmd").handlers:
        if pending and isinstance(handler, _PendingFileLog):
            paths.extend(handler.destinations())
        elif isinstance(handler, _MPIHandler):
            paths.append(handler.path)
    return paths


def activate_file_logging() -> None:
    """Open the checked log and publish its startup records once."""
    logger = logging.getLogger("deepmd")
    for handler in logger.handlers[:]:
        if isinstance(handler, _PendingFileLog):
            destination = handler.open()
            logger.removeHandler(handler)
            handler.close()
            logger.addHandler(destination)


def set_log_handles(
    level: int,
    log_path: Path | None = None,
    mpi_log: str | None = None,
    *,
    protected_paths: Iterable[str | Path] = (),
    startup: ExitStack | None = None,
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
    protected_paths : iterable of str or Path, optional
        Input and output files that the effective rank log must not modify.
    startup : ExitStack or None, optional
        Hold startup records until the workflow validates all outputs. Leaving
        the stack before activation discards the unverified file destination.

    Raises
    ------
    RuntimeError
        If MPI logging is requested without ``mpi4py`` or the MPI file
        owners differ from the launcher ranks.

    Notes
    -----
    When ``RANK`` is present and MPI logging is not requested, console INFO
    records default to ``LOCAL_RANK == 0``. DEBUG and WARNING records default
    to every rank. Pass ``extra={"rank_scope": "global"}`` to log only on
    rank zero. Other scopes are ``"node"`` and ``"all"``. Each rank reports
    its own errors regardless of scope. Without ``LOCAL_RANK``, node scope
    falls back to global rank zero. File handlers retain all emitted records
    at the selected level. Native stderr output and Python warnings are not
    redirected or suppressed.

    Console records emitted by every rank carry a compact ``[rank=N]`` label.
    Node and global summaries keep the single-process format. Per-rank files
    identify their owner by filename and keep the standard file format.
    """
    rank = size = context = None
    if mpi_log:
        try:
            from mpi4py import (
                MPI,
            )
        except ImportError as e:
            raise RuntimeError("MPI logging requires mpi4py.") from e
        rank = MPI.COMM_WORLD.Get_rank()
        size = MPI.COMM_WORLD.Get_size()
        if log_path is not None:
            owner = int(os.environ.get("RANK", rank))
            workers = int(os.environ.get("WORLD_SIZE", size))
            if (rank, size) != (owner, workers):
                raise RuntimeError(
                    f"MPI rank {rank} of {size} cannot own the log for launcher "
                    f"rank {owner} of {workers}. Omit --mpi-log under torchrun."
                )
    elif "RANK" in os.environ:
        context = _DistributedLogContext.from_environment()

    config = _LogHandlerConfig(
        level=level,
        context=context,
        mpi_rank=rank,
        mpi_size=size,
        mpi_master=mpi_log == "master",
    )
    handlers = [config.create_handler()]
    if log_path is not None:
        world_size = 1
        if mpi_log == "workers":
            world_size = size
        elif context is not None:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
        file = _PendingFileLog(log_path, config, mpi_log, world_size, startup)
        protected = tuple(protected_paths)
        if startup is None or protected:
            check_output_paths(file.destinations(), protected)
        if not config.mpi_master or rank == 0:
            if startup is None:
                handlers.append(file.open())
            else:
                startup.callback(file.close)
                startup.callback(logging.getLogger("deepmd").removeHandler, file)
                handlers.append(file)

    _replace_handlers(level, handlers)
