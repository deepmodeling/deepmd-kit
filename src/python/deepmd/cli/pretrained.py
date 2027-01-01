# SPDX-License-Identifier: LGPL-3.0-or-later
"""Download registered pretrained models."""

import argparse
from pathlib import (
    Path,
)

from deepmd.pretrained.registry import (
    available_model_names,
)

from .arguments import (
    add_log_arguments,
    command,
    configure_logging,
)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Offer downloads only when the registry contains verified models."""
    names = available_model_names()
    if not names:
        return
    parser = command(
        commands, "pretrained", _download, "Fetch a registered pretrained model."
    )
    actions = parser.add_subparsers(dest="pretrained_command", required=True)
    download = actions.add_parser(
        "download",
        help="Download a model and verify its checksum.",
        description="Print the verified model path, reusing a valid cached file.",
    )
    add_log_arguments(download, suppress_defaults=True)
    download.add_argument("MODEL", choices=names, help="Registered model name.")
    download.add_argument(
        "--cache-dir", type=Path, help="Directory for downloaded models."
    )


def _download(args: argparse.Namespace) -> None:
    from deepmd.pretrained.download import (
        download_model,
        download_path,
    )

    configure_logging(args, [download_path(args.MODEL, args.cache_dir)])
    path = download_model(args.MODEL, cache_dir=args.cache_dir)
    print(path)  # noqa: T201
