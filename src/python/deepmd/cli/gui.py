# SPDX-License-Identifier: LGPL-3.0-or-later
"""Start the optional DP-GUI training configuration editor."""

import argparse

from .arguments import (
    command,
    configure_logging,
)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Register the editor without importing its server."""
    parser = command(
        commands,
        "gui",
        _gui,
        "Edit training inputs in a browser with the optional dpgui package.",
        example="dp gui --port 6042",
    )
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=6042,
        help="Server port. Defaults to %(default)s.",
    )
    parser.add_argument(
        "--bind_all",
        action="store_true",
        help="Expose the editor on all network interfaces. Defaults to local access.",
    )


def _gui(args: argparse.Namespace) -> None:
    configure_logging(args)
    try:
        from dpgui import (
            start_dpgui,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "dpgui":
            raise
        raise ModuleNotFoundError(
            "Install the editor with 'pip install dpgui' before running 'dp gui'."
        ) from exc
    start_dpgui(port=args.port, bind_all=args.bind_all)
