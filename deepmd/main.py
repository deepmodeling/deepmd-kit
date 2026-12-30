# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-line interface for DeePMD-kit."""

import argparse
import logging
from pathlib import (
    Path,
)

from deepmd import (
    __version__,
    skills,
)
from deepmd.entrypoints import (
    evaluate,
    export,
    training,
)
from deepmd.entrypoints.arguments import (
    command,
)
from deepmd.pretrained.registry import (
    available_model_names,
)


def get_ll(log_level: str) -> int:
    """Convert a verbosity number or logging name to a logging level."""
    if log_level.isdigit():
        return (4 - int(log_level)) * 10
    return getattr(logging, log_level)


def _doc(args: argparse.Namespace) -> None:
    from deepmd.entrypoints.doc import (
        doc_train_input,
    )

    doc_train_input(out_type=args.out_type, multi_task=args.multi_task)


def _gui(args: argparse.Namespace) -> None:
    from deepmd.entrypoints.gui import (
        start_dpgui,
    )

    start_dpgui(port=args.port, bind_all=args.bind_all)


def _show(args: argparse.Namespace) -> None:
    from deepmd.entrypoints.show import (
        show,
    )

    show(INPUT=args.INPUT, ATTRIBUTES=args.ATTRIBUTES)


def main_parser() -> argparse.ArgumentParser:
    """Build the command tree without importing the model execution runtime."""
    parser = argparse.ArgumentParser(
        description="DeePMD-kit: train and evaluate models of atomistic systems.",
        epilog="Discover bundled workflow guides: dp skills list.",
    )
    parser.add_argument(
        "--version", action="version", version=f"DeePMD-kit v{__version__}"
    )
    commands = parser.add_subparsers(title="Commands", dest="command")
    training.add_commands(commands)
    export.add_commands(commands)
    evaluate.add_commands(commands)
    show = command(commands, "show", _show, "Inspect a checkpoint or frozen model.")
    show.add_argument("INPUT", help="Model file.")
    show.add_argument(
        "ATTRIBUTES",
        choices=(
            "model-branch",
            "type-map",
            "descriptor",
            "fitting-net",
            "size",
            "observed-type",
            "serialization-tree",
        ),
        nargs="+",
    )

    doc = command(
        commands,
        "doc-train-input",
        _doc,
        "Print training input documentation or schema.",
    )
    doc.add_argument(
        "--out-type",
        default="rst",
        choices=("rst", "json", "json_schema"),
        help="Output format.",
    )
    doc.add_argument(
        "--multi-task", action="store_true", help="Describe multi-task inputs."
    )
    gui = command(commands, "gui", _gui, "Launch the training configuration editor.")
    gui.add_argument("-p", "--port", type=int, default=6042, help="Server port.")
    gui.add_argument(
        "--bind_all", action="store_true", help="Listen on all network interfaces."
    )
    skills.add_parser(commands)
    if names := available_model_names():
        from deepmd.pretrained.entrypoints import (
            pretrained_entrypoint,
        )

        pretrained = command(
            commands, "pretrained", pretrained_entrypoint, "Manage pretrained models."
        )
        actions = pretrained.add_subparsers(dest="pretrained_command", required=True)
        download = actions.add_parser("download", help="Download a pretrained model.")
        download.add_argument("MODEL", choices=names)
        download.add_argument("--cache-dir", help="Directory for downloaded models.")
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
