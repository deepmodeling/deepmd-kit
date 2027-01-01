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

from deepmd.execution.kernels.device.nv.launch.tables import (
    device_table_key,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    resolve_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
    )

    from deepmd.execution.kernels.matching.compact import (
        CanonicalRoute,
    )

log = logging.getLogger(__name__)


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
    log.setLevel(logging.DEBUG)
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


# At least one full block and a tail for every candidate edge tile.
CHECK_EDGES = 257


def block_diagonal_wigner(n_edge: int, lmax: int, device: torch.device) -> torch.Tensor:
    """Generate an fp32 block-diagonal stand-in for Wigner D with shape (E, D, D)."""
    dim = (lmax + 1) ** 2
    wigner = torch.zeros(n_edge, dim, dim, device=device, dtype=torch.float32)
    for degree in range(lmax + 1):
        lo, hi = degree**2, (degree + 1) ** 2
        wigner[:, lo:hi, lo:hi].normal_()
    return wigner


def benchmark_launch(
    run: Callable[[], object], *, iters: int = 20, warmup: int = 3
) -> float:
    """Return mean device time per launch in milliseconds on the active stream."""
    for _ in range(warmup):
        run()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        run()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iters


def best_launch(
    family: str,
    candidates: Iterable[tuple[int, ...]],
    prepare: Callable[..., Callable[[], object]],
    validate: Callable[..., bool],
    rejected: tuple[type[Exception], ...],
    *,
    iters: int = 20,
    warmup: int = 3,
    verbose: bool = True,
) -> tuple[int, ...]:
    """Time each launch and check candidates in order of increasing duration.

    The validation runs outside the timed region. A short probe can exercise
    a partial edge tile independently of the benchmark graph size.
    """
    ranked = []
    for config in candidates:
        try:
            elapsed = benchmark_launch(prepare(*config), iters=iters, warmup=warmup)
        except rejected as error:
            if verbose:
                log.debug("%s %s rejected: %s", family, config, error)
            continue
        if verbose:
            log.debug("%s %s %.3f ms", family, config, elapsed)
        ranked.append((elapsed, config))

    for elapsed, config in sorted(ranked):
        try:
            valid = validate(*config)
        except rejected as error:
            if verbose:
                log.debug("%s %s rejected: %s", family, config, error)
            continue
        if valid:
            if verbose:
                log.debug("BEST %s %s %.3f ms", family, config, elapsed)
            return config
        log.warning("%s %s failed numerical validation", family, config)
    raise RuntimeError(f"No launch configuration passed validation for {family}.")


@torch.no_grad()
def relative_peak_error(value: torch.Tensor, target: torch.Tensor) -> float:
    """Normalize the maximum absolute error by the reference peak."""
    if value.shape != target.shape:
        return float("inf")
    dtype = torch.promote_types(
        torch.float32, torch.promote_types(value.dtype, target.dtype)
    )
    reference = target.to(dtype)
    error = (value.to(dtype) - reference).abs().amax()
    return float(error / reference.abs().amax().clamp_min(1e-30))


def launch_matches(
    outputs: torch.Tensor | tuple[torch.Tensor, ...],
    reference: torch.Tensor | tuple[torch.Tensor, ...],
) -> bool:
    """Bound the peak error of each output relative to its own reference scale."""
    actual = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
    expected = (reference,) if isinstance(reference, torch.Tensor) else reference
    if len(actual) != len(expected):
        return False
    for value, target in zip(actual, expected, strict=True):
        # The training gate sums three bfloat16 products before the final
        # store. Allow for intermediate rounding against the float32 reference.
        tolerance = max(5e-6, 2 * torch.finfo(value.dtype).eps)
        if not relative_peak_error(value, target) <= tolerance:
            return False
    return True


def run_autotune(
    model: torch.nn.Module, device: torch.device, lower_kind: str | CanonicalRoute
) -> None:
    """Measure fitting launches for a compact evaluator.

    Graph evaluators use the built-in launches.
    A measurement failure leaves the built-in defaults available to the trace.
    """
    if not is_nvidia(device) or not torch.cuda.is_available():
        return
    route = None if isinstance(lower_kind, str) else lower_kind
    if route is not None and route.fitting_networks:
        from tools.kernels.fitting_routes import (
            tune_fitting_routes,
        )

        try:
            tune_fitting_routes(model, route)
        except (ImportError, RuntimeError):
            log.warning(
                "Autotuner graph_fitting_routes failed. Keeping default launches.",
                exc_info=True,
            )
