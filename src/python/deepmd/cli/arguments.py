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


def parse_log_level(log_level: str) -> int:
    """Convert a verbosity number or logging name to a logging level."""
    if log_level.isdigit():
        return (4 - int(log_level)) * 10
    return getattr(logging, log_level)


class _SelectTask(argparse.Action):
    """Keep one request word and diagnose incompatible option spellings."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str,
        option_string: str,
    ) -> None:
        if namespace.task is not None and namespace.task != values:
            parser.error(
                f"Conflicting task selections {namespace.task_option} {namespace.task} "
                f"and {option_string} {values}."
            )
        namespace.task = values
        namespace.task_option = option_string


def task_option(
    parser: argparse.ArgumentParser,
    *,
    help: str = "Select a checkpoint task by name or alias.",
) -> None:
    """Normalize the accepted task selectors to the same argument."""
    parser.add_argument("--task", action=_SelectTask, metavar="NAME", help=help)
    parser.add_argument(
        "--head",
        "--model-branch",
        action=_SelectTask,
        dest="task",
        help=argparse.SUPPRESS,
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


def data_options(parser: argparse.ArgumentParser) -> argparse._MutuallyExclusiveGroup:
    """Select a system directory or a list of systems."""
    data = parser.add_mutually_exclusive_group()
    system_option(data)
    data.add_argument(
        "-f",
        "--datafile",
        help="Read one path per line relative to the launch directory. "
        "Search each path recursively, preserving order and repetitions.",
    )
    return data
