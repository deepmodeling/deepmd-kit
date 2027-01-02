# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-line interface for DeePMD-kit."""

import argparse
import os

from deepmd import (
    __version__,
)
from deepmd.cli import (
    doc,
    evaluate,
    export,
    pretrained,
    show,
    skills,
    training,
)
from deepmd.cli.arguments import (
    parse_log_level,
)


def main_parser() -> argparse.ArgumentParser:
    """Build the command tree without importing the model execution runtime."""
    parser = argparse.ArgumentParser(
        prog="dp",
        description="Train, evaluate and deploy atomistic models with DeePMD-kit.",
        epilog=(
            "Run 'dp COMMAND --help' for options and 'dp skills list' for guides.\n"
            "Run 'dp skills example water' to copy the two-step water example.\n"
            "In water/, run 'export DEVICE=cpu' before 'dp train quickstart/dpa4c.json'."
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
        options.log_level = parse_log_level(options.log_level)
    return options


def _configure_runtime() -> None:
    """Set defaults before PyTorch initializes its logging and CUDA allocator."""
    os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
    # Expandable segments conflict with Open MPI over UCX. Both allocator
    # environment variables can express a caller's explicit allocation policy.
    if os.environ.keys().isdisjoint(
        {
            "PYTORCH_ALLOC_CONF",
            "PYTORCH_CUDA_ALLOC_CONF",
            "OMPI_COMM_WORLD_RANK",
            "PMIX_RANK",
            "PMI_RANK",
            "MV2_COMM_WORLD_RANK",
        }
    ):
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"


def main(args: list[str] | None = None) -> None:
    """Execute the selected command."""
    options = parse_args(args)
    if options.command in {
        "train",
        "freeze",
        "change-bias",
        "moe-merge",
        "test",
        "embed",
        "model-devi",
        "neighbor-stat",
    }:
        _configure_runtime()
        from deepmd.execution.runtime.threads import (
            configure_threads,
        )

        configure_threads()
    if options.command is not None:
        options.handler(options)
