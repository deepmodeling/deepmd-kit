# SPDX-License-Identifier: LGPL-3.0-or-later
"""DP-GUI entrypoint."""

import argparse
from typing import (
    Any,
)

from .arguments import (
    command,
)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Bind the optional training configuration editor."""
    parser = command(commands, "gui", _gui, "Launch the training configuration editor.")
    parser.add_argument("-p", "--port", type=int, default=6042, help="Server port.")
    parser.add_argument(
        "--bind_all", action="store_true", help="Listen on all network interfaces."
    )


def _gui(args: argparse.Namespace) -> None:
    start_dpgui(port=args.port, bind_all=args.bind_all)


def start_dpgui(*, port: int, bind_all: bool, **kwargs: Any) -> None:
    """Host DP-GUI server.

    Parameters
    ----------
    port : int
        The port to serve DP-GUI on.
    bind_all : bool
        Serve on all public interfaces. This will expose your DP-GUI instance
        to the network on both IPv4 and IPv6 (where available).
    **kwargs
        additional arguments

    Raises
    ------
    ModuleNotFoundError
        The dpgui package is not installed
    """
    try:
        from dpgui import (
            start_dpgui,
        )
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "To use DP-GUI, please install the dpgui package:\npip install dpgui"
        ) from e
    start_dpgui(port=port, bind_all=bind_all)
