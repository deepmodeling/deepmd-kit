# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common command-line options independent of the execution runtime."""

import argparse
import logging
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
)
from contextlib import (
    ExitStack,
    contextmanager,
)
from pathlib import (
    Path,
)


def command(
    commands: argparse._SubParsersAction,
    name: str,
    handler: Callable[[argparse.Namespace], None],
    description: str,
    *,
    example: str | None = None,
) -> argparse.ArgumentParser:
    """Register a command together with its implementation and logging controls."""
    parser = commands.add_parser(
        name,
        help=description,
        description=description,
        epilog=example,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.set_defaults(handler=handler)
    add_log_arguments(parser)
    return parser


def add_log_arguments(
    parser: argparse.ArgumentParser, *, suppress_defaults: bool = False
) -> None:
    """Add logging options, preserving parent values on nested commands."""
    parser.add_argument(
        "-v",
        "--log-level",
        choices=("DEBUG", "3", "INFO", "2", "WARNING", "1", "ERROR", "0"),
        default=argparse.SUPPRESS if suppress_defaults else "INFO",
        metavar="LEVEL",
        help="Log level. Use ERROR (0), WARNING (1), INFO (2, default) or DEBUG (3).",
    )
    parser.add_argument(
        "-l",
        "--log-path",
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Write logs to this file.",
    )


def get_ll(log_level: str) -> int:
    """Convert a verbosity number or logging name to a logging level."""
    if log_level.isdigit():
        return (4 - int(log_level)) * 10
    return getattr(logging, log_level)


def configure_logging(
    args: argparse.Namespace,
    paths: Iterable[str | Path | None] = (),
    *,
    startup: ExitStack | None = None,
) -> None:
    """Open the rank log after the command has identified its other files."""
    from deepmd.loggers import (
        set_log_handles,
    )

    set_log_handles(
        args.log_level,
        Path(args.log_path) if args.log_path else None,
        mpi_log=getattr(args, "mpi_log", None),
        protected_paths=(path for path in paths if path is not None),
        startup=startup,
    )


@contextmanager
def deferred_logging(
    args: argparse.Namespace, paths: Iterable[str | Path | None]
) -> Iterator[list[Path]]:
    """Reserve the log while the workflow resolves data-dependent paths."""
    from deepmd.loggers import (
        activate_file_logging,
        log_destinations,
    )

    with ExitStack() as startup:
        configure_logging(args, paths, startup=startup)
        yield log_destinations()
        activate_file_logging()


def task_option(
    parser: argparse.ArgumentParser,
    *,
    dest: str = "head",
    default: str | None = None,
    help: str = "Select a multi-task checkpoint branch by name or alias.",
) -> None:
    """Select the prediction head of a multi-task checkpoint."""
    parser.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest=dest,
        default=default,
        metavar="NAME",
        help=help,
    )


def system_option(
    parser: argparse.ArgumentParser | argparse._MutuallyExclusiveGroup,
) -> None:
    """Search for systems from an explicit path or the current directory."""
    parser.add_argument(
        "-s",
        "--system",
        default=".",
        help="Search recursively from this path (default: current directory). "
        "To search HDF5, specify the file or group explicitly.",
    )


def data_options(
    parser: argparse.ArgumentParser,
    *,
    datafile_help: str = "Read one system path per line without a recursive search.",
) -> argparse._MutuallyExclusiveGroup:
    """Select a system directory or a list of systems."""
    data = parser.add_mutually_exclusive_group()
    system_option(data)
    data.add_argument("-f", "--datafile", help=datafile_help)
    return data
