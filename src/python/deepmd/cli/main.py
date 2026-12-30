# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-line interface for DeePMD-kit."""

import argparse
import logging
from pathlib import (
    Path,
)

from deepmd import (
    __version__,
)
from deepmd.cli import (
    doc,
    evaluate,
    export,
    gui,
    pretrained,
    show,
    skills,
    training,
)


def get_ll(log_level: str) -> int:
    """Convert a verbosity number or logging name to a logging level."""
    if log_level.isdigit():
        return (4 - int(log_level)) * 10
    return getattr(logging, log_level)


def main_parser() -> argparse.ArgumentParser:
    """Build the command tree without importing the model execution runtime."""
    parser = argparse.ArgumentParser(
        prog="dp",
        description="Train, evaluate and deploy atomistic models with DeePMD-kit.",
        epilog=(
            "Run 'dp COMMAND --help' for options and 'dp skills list' for guides.\n"
            "Run 'dp skills example water' to copy the two-step water example.\n"
            "From the water directory, run 'dp train quickstart/dpa4c.json'."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"DeePMD-kit v{__version__}"
    )
    commands = parser.add_subparsers(
        title="Commands", dest="command", metavar="COMMAND"
    )
    training.add_commands(commands)
    export.add_commands(commands)
    evaluate.add_commands(commands)
    show.add_command(commands)
    doc.add_command(commands)
    gui.add_command(commands)
    skills.add_parser(commands)
    pretrained.add_command(commands)
    return parser


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse a command and its arguments."""
    parser = main_parser()
    options = parser.parse_args(args)
    if options.command is None:
        parser.print_help()
    elif hasattr(options, "log_level"):
        options.log_level = get_ll(options.log_level)
    return options


def main(args: list[str] | None = None) -> None:
    """Execute the selected command."""
    options = parse_args(args)
    if options.command is None:
        return
    if hasattr(options, "log_level"):
        from deepmd.loggers import (
            set_log_handles,
        )

        set_log_handles(
            options.log_level,
            Path(options.log_path) if options.log_path else None,
            mpi_log=getattr(options, "mpi_log", None),
        )
    options.handler(options)
