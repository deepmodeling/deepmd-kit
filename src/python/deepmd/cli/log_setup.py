# SPDX-License-Identifier: LGPL-3.0-or-later
"""Configure command-scoped diagnostics and rank-specific reporting."""

import logging
import os
import sys
from collections.abc import (
    Iterator,
)
from contextlib import (
    ExitStack,
    contextmanager,
)
from pathlib import (
    Path,
)

from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.log_file import (
    LogFile,
    log_destinations,
    reserve_log,
)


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
            file = LogFile(Path(log_path), append=rank is not None)
            file.setFormatter(
                logging.Formatter(
                    "[%(asctime)s] DEEPMD %(levelname)-7s %(name)-45s %(message)s"
                )
            )
            handlers.append(file)
        for handler in handlers:
            handler.setLevel(level)
            logger.addHandler(handler)
            resources.callback(handler.close)
            resources.callback(logger.removeHandler, handler)
        resources.enter_context(reserve_log(file))
        if file is not None and protected_paths:
            check_output_paths(
                log_destinations(),
                (path for path in protected_paths if path is not None),
            )
        yield
