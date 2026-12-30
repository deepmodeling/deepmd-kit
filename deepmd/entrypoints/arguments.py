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
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.set_defaults(handler=handler)
    parser.add_argument(
        "-v",
        "--log-level",
        choices=("DEBUG", "3", "INFO", "2", "WARNING", "1", "ERROR", "0"),
        default="INFO",
        help="Logging level, from 0 (ERROR) to 3 (DEBUG).",
    )
    parser.add_argument("-l", "--log-path", help="Write logs to this file.")
    return parser


def task_option(
    parser: argparse.ArgumentParser, *, dest: str = "head", default: str | None = None
) -> None:
    """Select the prediction head of a multi-task checkpoint."""
    parser.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest=dest,
        default=default,
        help="Task name or alias in a multi-task checkpoint.",
    )


def data_options(parser: argparse.ArgumentParser) -> argparse._MutuallyExclusiveGroup:
    """Select a system directory or a list of systems."""
    data = parser.add_mutually_exclusive_group()
    data.add_argument(
        "-s",
        "--system",
        default=".",
        help="System path or directory to search recursively.",
    )
    data.add_argument("-f", "--datafile", help="File with one system path per line.")
    return data
