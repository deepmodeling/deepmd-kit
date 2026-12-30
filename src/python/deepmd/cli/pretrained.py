# SPDX-License-Identifier: LGPL-3.0-or-later
"""Download registered pretrained models."""

import argparse
import logging
from pathlib import (
    Path,
)

from deepmd.pretrained.registry import (
    available_model_names,
)

from .arguments import (
    command,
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
    download.add_argument("MODEL", choices=names, help="Registered model name.")
    download.add_argument(
        "--cache-dir", type=Path, help="Directory for downloaded models."
    )


def _download(args: argparse.Namespace) -> None:
    from deepmd.pretrained.download import (
        download_model,
    )

    path = download_model(args.MODEL, cache_dir=args.cache_dir)
    logging.getLogger(__name__).info("Pretrained model path: %s", path)
    print(path)  # noqa: T201
