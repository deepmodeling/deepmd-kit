# SPDX-License-Identifier: LGPL-3.0-or-later
"""Search cuTile launch configurations for DPA4 on an NVIDIA GPU.

Run from the repository root with cuda.tile installed::

    python tools/kernels/sweep_cutile_dpa4.py --lmax 2 --cf 32
    python tools/kernels/sweep_cutile_dpa4.py --lmax 2 --cf 32 --kernels force_assembly

Each pair is (tile width, occupancy). Merge the printed device entry into
BUILTIN_TILE_CONFIGS in deepmd.execution.kernels.launch.gpu.nv.cutile_config_data.
Use the full graph size for table generation. Smaller --edges values are useful
for checking launches but can favor launch latency over saturated throughput.
"""

from __future__ import (
    annotations,
)

from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
)

import torch
from sweep import (
    best_launch,
    print_table,
    setup_device,
    sweep_parser,
)

from deepmd.execution.kernels.dpa4.gpu.nv.cutile import (
    flash_atten,
    so2_mixing_stack,
    so2_rotate_mix,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cutile.indexing import (
    SO2TileLayout,
)
from deepmd.execution.kernels.graph.gpu.nv import cutile_force as force_assembly
from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
    CUTILE_AVAILABLE,
    LaunchConfig,
    register_tile_configs,
    tile_config,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

__all__ = ["sweep_layout"]

_DEFAULT_EDGES = 1264000

#: Candidate tile widths per family. Every entry is a power of two, as the tile
#: model requires, and the ranges bracket the measured optimum on Blackwell with
#: room on both sides.
_CANDIDATES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "rotate_mix_fwd": ((32, 64, 128, 256), (0, 2, 3, 4)),
    "rotate_mix_bwd": ((4, 8, 16, 32), (0, 2, 3, 4)),
    "mixing_stack_fwd": ((16, 32, 64), (0, 1, 2, 3)),
    "mixing_stack_bwd": ((16, 32, 64), (0, 1, 2, 3)),
    "flash_fwd": ((16, 32, 64), (0, 2, 3, 4)),
    "flash_bwd": ((16, 32, 64, 128), (0, 2, 3, 4)),
    "force_assembly": ((4, 8, 16, 32), (0,)),
}


def _block_diagonal(n_edge: int, lmax: int, device: torch.device) -> torch.Tensor:
    """Return a random Wigner-D stack supported on its degree blocks."""
    dim = (lmax + 1) ** 2
    wigner = torch.zeros(n_edge, dim, dim, device=device, dtype=torch.float32)
    for degree in range(lmax + 1):
        lo, hi = degree * degree, (degree + 1) ** 2
        wigner[:, lo:hi, lo:hi].normal_()
    return wigner


def _probe(
    family: str,
    layout: SO2TileLayout,
    n_focus: int,
    n_head: int,
    n_local: int,
    n_extended: int,
    n_edge: int,
    device: torch.device,
) -> Callable[[], object]:
    """Allocate only the operands used by this family, once for all candidates."""
    randn = partial(torch.randn, device=device, dtype=torch.float32)
    cf, dim, c_wide = layout.focus_dim, layout.dim, n_focus * layout.focus_dim
    if family in ("mixing_stack_fwd", "mixing_stack_bwd"):
        activation = randn(n_focus, n_edge, layout.row)
        width0, width1 = layout.n_m0 * cf, layout.n_m1 * cf
        w0 = randn(layout.n_layers, n_focus, width0, width0)
        w1 = randn(layout.n_layers, n_focus, width1, width1)
        gw = randn(layout.n_gated, n_focus, cf, layout.lmax * cf)
        packed = so2_mixing_stack.pack_weights(w0, w1, gw, layout)
        if family == "mixing_stack_fwd":
            return partial(so2_mixing_stack._launch_forward, activation, packed, layout)
        grad = randn(n_edge, n_focus, layout.row)
        return partial(
            so2_mixing_stack._launch_backward, activation, grad, packed, layout
        )

    # The destination-major ordering distributes every edge across local atoms,
    # even when the edge count is not a multiple of the number of local atoms.
    def destinations() -> tuple[torch.Tensor, torch.Tensor]:
        order = torch.arange(n_edge, device=device, dtype=torch.long)
        return order, order * n_local // n_edge

    def source_segments(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        order = torch.argsort(src)
        return order, flash_atten.build_row_ptr(src.index_select(0, order), n_extended)

    if family == "force_assembly":
        # Both CSR views have the extended atom axis for force assembly.
        dst_order, dst = destinations()
        src_order, src_row_ptr = source_segments(
            torch.randint(n_extended, (n_edge,), device=device, dtype=torch.long)
        )
        return partial(
            force_assembly._launch_forward,
            randn(n_edge, 3),
            randn(n_edge, 3),
            dst_order,
            flash_atten.build_row_ptr(dst, n_extended).long(),
            src_order,
            src_row_ptr.long(),
        )

    wigner = _block_diagonal(n_edge, layout.lmax, device)
    if family in ("rotate_mix_fwd", "rotate_mix_bwd"):
        # Sources include periodic images and have much shorter CSR segments.
        src = torch.randint(n_extended, (n_edge,), device=device, dtype=torch.long)
        x = randn(n_extended, dim, c_wide)
        mixer = randn(n_edge, layout.kernel_size)
        channel = randn(c_wide)
        if family == "rotate_mix_fwd":
            return partial(
                so2_rotate_mix._launch_forward,
                x,
                src,
                wigner,
                mixer,
                channel,
                layout,
                n_focus,
            )
        return partial(
            so2_rotate_mix._launch_backward,
            randn(n_focus, n_edge, layout.row),
            x,
            *source_segments(src),
            wigner,
            mixer,
            channel,
            layout,
            n_focus,
        )

    dst_order, dst = destinations()
    x_local = randn(n_edge, n_focus, 3 * layout.lmax + 1, cf)
    alpha = torch.rand(n_edge, n_focus, n_head, device=device, dtype=torch.float32)
    rescale = tuple((torch.rand(dim, device="cpu", dtype=torch.float32) + 0.5).tolist())
    if family == "flash_fwd":
        return partial(
            flash_atten._launch_forward,
            x_local,
            wigner,
            rescale,
            alpha,
            dst_order,
            flash_atten.build_row_ptr(dst, n_local),
            layout,
            n_focus,
            n_head,
        )
    grad_node = randn(n_local, dim, c_wide)
    return partial(
        flash_atten._launch_backward,
        grad_node,
        x_local,
        wigner,
        rescale,
        alpha,
        dst,
        layout,
        n_focus,
        n_head,
    )


def _sweep_family(
    family: str,
    key: tuple[int, ...],
    probe: Callable[[], object],
    verbose: bool,
) -> LaunchConfig:
    import cuda.tile as ct

    def prepare(tile: int, occupancy: int) -> Callable[[], object]:
        register_tile_configs(family, key, LaunchConfig(tile, occupancy))
        return probe

    winner = tile_config(family, key)
    try:
        config = best_launch(
            family,
            _CANDIDATES[family],
            prepare,
            (ct.TileCompilerExecutionError, ct.TileCompilerTimeoutError),
            iters=30,
            warmup=8,
            verbose=verbose,
        )
        winner = LaunchConfig(*config)
    finally:
        register_tile_configs(family, key, winner)
    return winner


def sweep_layout(
    lmax: int,
    focus_dim: int,
    n_layers: int = 3,
    n_focus: int = 1,
    n_head: int = 1,
    n_local: int = 8000,
    n_extended: int = 216000,
    n_edge: int = _DEFAULT_EDGES,
    families: tuple[str, ...] = tuple(_CANDIDATES),
    verbose: bool = True,
) -> dict[str, LaunchConfig]:
    """Sweep one block layout and register the winning configuration of each family.

    Parameters
    ----------
    lmax, focus_dim, n_layers, n_focus, n_head : int
        Block layout to tune.
    n_local, n_extended, n_edge : int
        Graph size to tune at. The defaults describe an 8000-atom periodic cell
        at the production cutoff and saturate a Blackwell-class device.
    families : tuple[str, ...]
        Families to sweep. The default covers all tunable families.
    verbose : bool
        Print each candidate as it is measured.

    Returns
    -------
    dict[str, LaunchConfig]
        The winning configuration of each swept family, already registered.

    Raises
    ------
    RuntimeError
        If the compiler rejects every candidate of a family.
    """
    device = torch.device("cuda")
    layout = SO2TileLayout(lmax=lmax, focus_dim=focus_dim, n_layers=n_layers)
    keys = {name: () if name == "force_assembly" else layout.key for name in families}
    winners = {}
    for family, key in keys.items():
        winners[family] = _sweep_family(
            family,
            key,
            _probe(
                family, layout, n_focus, n_head, n_local, n_extended, n_edge, device
            ),
            verbose,
        )
    if verbose:
        print_table(
            "cutile_config_data.py",
            {name: {keys[name]: winner} for name, winner in winners.items()},
        )
    return winners


def main() -> None:
    """Measure an explicit cuTile block layout on one CUDA device."""
    parser = sweep_parser(
        "Sweep cuTile DPA4 launch configurations.",
        tuple(_CANDIDATES),
        require_shape=True,
        default_edges=_DEFAULT_EDGES,
    )
    args = parser.parse_args()
    if not CUTILE_AVAILABLE:
        parser.error("The cuTile sweep requires cuda.tile.")
    setup_device(parser, args.device)
    sweep_layout(args.lmax, args.cf, n_edge=args.edges, families=args.kernels)


if __name__ == "__main__":
    main()
