# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline launch searches on an NVIDIA GPU."""

from __future__ import (
    annotations,
)

import argparse
import itertools
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.execution.kernels.launch.autotune import (
    benchmark_launch,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
    resolve_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )


def sweep_parser(
    description: str,
    groups: tuple[str, ...],
    *,
    require_shape: bool,
    default_edges: int | None = None,
) -> argparse.ArgumentParser:
    """Create the common shape and device arguments for a launch search."""

    def positive(value: str) -> int:
        count = int(value)
        if count < 1:
            raise argparse.ArgumentTypeError(
                f"expected a positive integer, got {count}"
            )
        return count

    def kernels(value: str) -> tuple[str, ...]:
        names = tuple(name.strip() for name in value.split(","))
        unknown = sorted(set(names) - set(groups))
        if unknown:
            raise argparse.ArgumentTypeError(f"unknown sweep groups: {unknown}")
        return names

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--cf", type=positive, required=require_shape, help="per-focus width"
    )
    parser.add_argument(
        "--lmax", type=positive, required=require_shape, help="maximum degree"
    )
    parser.add_argument(
        "--kernels",
        type=kernels,
        default=groups,
        help=f"comma-separated groups for an explicit shape: {', '.join(groups)}",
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
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    return device


def best_launch(
    family: str,
    axes: tuple[tuple[int, ...], ...],
    prepare: Callable[..., Callable[[], object]],
    rejected: tuple[type[Exception], ...],
    *,
    iters: int = 20,
    warmup: int = 3,
    verbose: bool = True,
) -> tuple[int, ...]:
    """Time the Cartesian grid, installing each candidate outside the timed loop."""
    best = None
    for config in itertools.product(*axes):
        run = prepare(*config)
        try:
            elapsed = benchmark_launch(run, iters=iters, warmup=warmup)
        except rejected as error:
            if verbose:
                print(f"{family} {config} rejected: {error}")
            continue
        if verbose:
            print(f"{family} {config}  {elapsed:.3f} ms")
        if best is None or elapsed < best[0]:
            best = elapsed, config
    if best is None:
        raise RuntimeError(f"No launch configuration succeeded for {family}.")
    if verbose:
        print(f"{family} -> {best[1]} at {best[0]:.3f} ms")
    return best[1]


def print_table(
    filename: str, entries: Mapping[str, Mapping[tuple[int, ...], object]]
) -> None:
    """Print the measured entries in the format of the installed launch tables."""
    print(f"\n# {filename} fragment (merge under the GPU name):")
    print(f'    "{torch.cuda.get_device_name()}": {{')
    for family, table in sorted(entries.items()):
        print(f'        "{family}": {{')
        for key, config in sorted(table.items()):
            print(f"            {key}: {config!r},")
        print("        },")
    print("    },")
