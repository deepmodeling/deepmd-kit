# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline launch searches on an NVIDIA GPU."""

from __future__ import (
    annotations,
)

import argparse
import logging
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.device import (
    resolve_device,
)
from deepmd.execution.kernels.launch.autotune import (
    device_table_key,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Mapping,
    )


def positive(value: str) -> int:
    """Parse a positive shape or graph extent."""
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {count}")
    return count


def sweep_parser(
    description: str,
    groups: tuple[str, ...],
    *,
    default_edges: int | None = None,
) -> argparse.ArgumentParser:
    """Create the common shape and device arguments for a launch search."""

    def kernels(value: str) -> tuple[str, ...]:
        names = tuple(name.strip() for name in value.split(","))
        unknown = sorted(set(names) - set(groups))
        if unknown:
            raise argparse.ArgumentTypeError(f"unknown sweep groups: {unknown}")
        return names

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cf", type=positive, help="per-focus width")
    parser.add_argument("--lmax", type=positive, help="maximum degree")
    parser.add_argument(
        "--kernels",
        type=kernels,
        help=f"comma-separated groups (default all): {', '.join(groups)}",
    )
    edge_default = default_edges or "width-scaled saturating count"
    parser.add_argument(
        "--edges",
        type=positive,
        default=default_edges,
        help=f"edge count (default: {edge_default})",
    )
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda:0")
    return parser


def setup_device(parser: argparse.ArgumentParser, requested: str) -> torch.device:
    """Bind allocations, timing events and launch tables to the same GPU."""
    try:
        device = resolve_device(requested)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if not is_nvidia(device):
        parser.error(f"An NVIDIA CUDA device is required, got {device}.")
    logging.basicConfig(format="%(message)s")
    logging.getLogger("deepmd.execution.kernels.launch.autotune").setLevel(
        logging.DEBUG
    )
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    return device


def print_table(
    filename: str,
    entries: Mapping[str, Mapping[tuple[int, ...], object]],
    devices: Iterable[str],
) -> None:
    """Print the measured entries in the format of the installed launch tables."""
    name = device_table_key(torch.cuda.get_device_name(), devices)
    print(
        f"\n# Merge these shape entries into the device and family tables in {filename}."
    )
    print(f'    "{name}": {{')
    for family, table in sorted(entries.items()):
        print(f'        "{family}": {{')
        for key, config in sorted(table.items()):
            print(f"            {key}: {config!r},")
        print("        },")
    print("    },")
