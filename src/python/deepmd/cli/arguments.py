# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common command-line options independent of the execution runtime."""

import argparse
import logging
from collections.abc import (
    Callable,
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


def _log_path(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("Expected a non-empty log file path.")
    return value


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
        type=_log_path,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Write logs to this file.",
    )


def get_ll(log_level: str) -> int:
    """Convert a verbosity number or logging name to a logging level."""
    if log_level.isdigit():
        return (4 - int(log_level)) * 10
    return getattr(logging, log_level)


def task_option(
    parser: argparse.ArgumentParser,
    *,
    dest: str = "head",
    help: str = "Select a multi-task checkpoint branch by name or alias.",
) -> None:
    """Select the prediction head of a multi-task checkpoint."""
    parser.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest=dest,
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
        help="Search recursively for datasets under this directory (default: current directory).",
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
