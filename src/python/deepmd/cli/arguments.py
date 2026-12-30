# SPDX-License-Identifier: LGPL-3.0-or-later
"""Common command-line options independent of the execution runtime."""

import argparse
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
    parser.add_argument(
        "-v",
        "--log-level",
        choices=("DEBUG", "3", "INFO", "2", "WARNING", "1", "ERROR", "0"),
        default="INFO",
        metavar="LEVEL",
        help="Log level. Use ERROR (0), WARNING (1), INFO (2, default) or DEBUG (3).",
    )
    parser.add_argument("-l", "--log-path", help="Write logs to this file.")
    return parser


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
        help="Search this path recursively. Defaults to the current directory.",
    )


def data_options(parser: argparse.ArgumentParser) -> argparse._MutuallyExclusiveGroup:
    """Select a system directory or a list of systems."""
    data = parser.add_mutually_exclusive_group()
    system_option(data)
    data.add_argument("-f", "--datafile", help="File with one system path per line.")
    return data
