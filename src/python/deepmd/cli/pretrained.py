# SPDX-License-Identifier: LGPL-3.0-or-later
"""Download registered pretrained models."""

import argparse
from pathlib import (
    Path,
)

from deepmd.cli.log_setup import (
    command_logging,
)
from deepmd.pretrained.registry import (
    DEFAULT_CACHE_PATH,
    EMPTY_REGISTRY_MESSAGE,
    available_model_names,
)

from .arguments import (
    add_log_arguments,
    command,
)


def add_command(commands: argparse._SubParsersAction) -> None:
    """List verified sources and explain how to proceed without a registry."""
    names = available_model_names()
    usage = "dp pretrained download MODEL --cache-dir ./weights"
    guidance = (
        "Print the verified path for a registered name, reusing a valid cached file.\n"
        "Pass a local .pt file directly to dp show or dp test."
        if names
        else EMPTY_REGISTRY_MESSAGE
    )
    parser = command(
        commands,
        "pretrained",
        _download,
        "Fetch a registered pretrained model.",
        example=usage if names else EMPTY_REGISTRY_MESSAGE,
    )
    actions = parser.add_subparsers(dest="pretrained_command", required=True)
    download = actions.add_parser(
        "download",
        help="Download a registered model and verify its checksum.",
        description=guidance,
        epilog=usage if names else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_log_arguments(download, suppress_defaults=True)
    download.add_argument(
        "MODEL",
        choices=names or None,
        help="Registered model name to download.",
    )
    download.add_argument(
        "--cache-dir",
        type=Path,
        help=f"Directory for downloaded models. Defaults to {DEFAULT_CACHE_PATH}.",
    )


def _download(args: argparse.Namespace) -> None:
    from deepmd.pretrained.download import (
        download_model,
        download_path,
    )

    destination = download_path(args.MODEL, args.cache_dir)
    with command_logging(args.log_level, args.log_path, destination):
        path = download_model(args.MODEL, cache_dir=args.cache_dir)
    print(path)  # noqa: T201
