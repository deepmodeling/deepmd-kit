# SPDX-License-Identifier: LGPL-3.0-or-later
"""Search cuTile launch configurations for DPA4 on an NVIDIA GPU.

Run from the repository root with cuda.tile installed::

    python tools/kernels/sweep_cutile_dpa4.py --lmax 2 --cf 32
    python tools/kernels/sweep_cutile_dpa4.py --kernels force_assembly --edges 16384

Each pair is (tile width, occupancy). Merge the printed shape entries into
BUILTIN_TILE_CONFIGS in deepmd.execution.kernels.device.nv.launch.cutile_config_data.
Use the full graph size for table generation. Smaller --edges values are useful
for checking launches but can favor launch latency over saturated throughput.
"""

from __future__ import (
    annotations,
)

import itertools
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
)

import torch
from sweep import (
    CHECK_EDGES,
    best_launch,
    block_diagonal_wigner,
    launch_matches,
    print_table,
    setup_device,
    sweep_parser,
)

from deepmd.execution.kernels.device.nv.dpa4.cutile import (
    flash_attention as flash_atten,
)
from deepmd.execution.kernels.device.nv.dpa4.cutile import (
    so2_mixing_stack,
    so2_rotate_mix,
)
from deepmd.execution.kernels.device.nv.dpa4.cutile.indexing import (
    SO2TileLayout,
)
from deepmd.execution.kernels.device.nv.dpa4.cutile.so2_value_path import (
    value_layout_supported,
)
from deepmd.execution.kernels.device.nv.graph import cutile_force as force_assembly
from deepmd.execution.kernels.device.nv.launch.cutile_configs import (
    _TABLES,
    CUTILE_AVAILABLE,
    LaunchConfig,
    register_tile_configs,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

__all__ = ["sweep_layout"]

type _Result = torch.Tensor | tuple[torch.Tensor, ...]
type _Probe = tuple[Callable[[], _Result], Callable[[], _Result]]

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


def _endpoints(
    n_edge: int,
    nodes: int,
    device: torch.device,
    *,
    source: bool,
    check: bool,
) -> torch.Tensor:
    """Use representative timed rows and a long row, a singleton and empty rows for validation."""
    if check:
        # The longest row spans several segments at every candidate width
        # and ends with a partial segment.
        key = torch.zeros(n_edge, device=device, dtype=torch.long)
        key[129:] = 1
        key[130:] = 2
        return key[torch.randperm(n_edge, device=device)] if source else key
    if source:
        return torch.randint(nodes, (n_edge,), device=device, dtype=torch.long)
    return torch.arange(n_edge, device=device, dtype=torch.long) * nodes // n_edge


def _force_probe(
    n_local: int, n_extended: int, n_edge: int, device: torch.device, *, check: bool
) -> _Probe:
    """Benchmark ordered destinations and verify both CSR representations."""
    dst = _endpoints(n_edge, n_local, device, source=False, check=check)
    src = _endpoints(n_edge, n_extended, device, source=True, check=check)
    grad = torch.randn(n_edge, 3, device=device, dtype=torch.float32)
    vec = torch.randn_like(grad)

    def reference() -> _Result:
        force = grad.new_zeros((n_extended, 3), dtype=torch.float64)
        vector = torch.where((src != dst)[:, None], grad, 0.0).double()
        force.index_add_(0, dst, vector).index_add_(0, src, -vector)
        virial = grad.new_zeros((n_extended, 9), dtype=torch.float64)
        outer = grad[:, :, None] * vec[:, None, :]
        virial.index_add_(0, src, -outer.reshape(-1, 9).double())
        pair = force.float(), virial.float()
        return pair + pair if check else pair

    _, row_ptr = edge_csr(dst, n_extended)
    ordered = partial(
        force_assembly._launch_forward,
        grad,
        vec,
        torch.stack((src, dst)),
        dst.new_empty(0),
        row_ptr,
        *edge_csr(src, n_extended),
    )
    if not check:
        return ordered, reference
    permutation = torch.randperm(n_edge, device=device)
    shuffled = partial(
        force_assembly._launch_forward,
        grad[permutation],
        vec[permutation],
        torch.stack((src[permutation], dst[permutation])),
        *edge_csr(dst[permutation], n_extended),
        *edge_csr(src[permutation], n_extended),
    )

    def both() -> _Result:
        return ordered() + shuffled()

    return both, reference


def _wigner_blocks(
    gradient: torch.Tensor, lmax: int, *, transposed: bool = False
) -> torch.Tensor:
    """Keep the derivative on the degree-diagonal support of each rotation."""
    from deepmd.execution.kernels.device.nv.dpa4.triton.rotation.wigner_packed import (
        dense_to_packed,
        packed_to_dense,
    )

    runs = dense_to_packed(gradient, lmax, transposed=transposed)
    return packed_to_dense(runs, lmax, transposed=transposed)


def _so2_probe(
    family: str,
    layout: SO2TileLayout,
    n_layers: int,
    n_focus: int,
    n_head: int,
    n_local: int,
    n_extended: int,
    n_edge: int,
    device: torch.device,
    *,
    check: bool,
) -> _Probe:
    """Allocate only the operands used by this family, once for all candidates."""
    randn = partial(torch.randn, device=device, dtype=torch.float32)
    cf, dim, c_wide = layout.focus_dim, layout.dim, n_focus * layout.focus_dim
    if family in ("mixing_stack_fwd", "mixing_stack_bwd"):
        activation = randn(n_focus, n_edge, layout.row)
        width0, width1 = layout.n_m0 * cf, layout.n_m1 * cf
        w0 = randn(n_layers, n_focus, width0, width0) / width0**0.5
        w1 = randn(n_layers, n_focus, width1, width1) / width1**0.5
        gw = randn(n_layers - 1, n_focus, cf, layout.lmax * cf) / cf**0.5
        packed = so2_mixing_stack.pack_weights(w0, w1, gw, layout.lmax, cf)
        backward = family == "mixing_stack_bwd"
        grad = randn(n_edge, n_focus, layout.row) if backward else None

        @torch.enable_grad()
        def stack_reference() -> torch.Tensor:
            from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_stack import (
                _mixing_stack_reference,
            )

            x = activation.detach().requires_grad_(backward)
            y = _mixing_stack_reference(
                x, x.new_empty(0), w0, w1, gw, layout.lmax, cf, False
            )[0]
            return torch.autograd.grad(y, x, grad)[0] if backward else y

        if backward:
            launch = partial(
                so2_mixing_stack._launch_backward, activation, grad, packed, layout
            )
        else:
            launch = partial(
                so2_mixing_stack._launch_forward, activation, packed, layout
            )
        return launch, stack_reference

    wigner = block_diagonal_wigner(n_edge, layout.lmax, device)
    if family in ("rotate_mix_fwd", "rotate_mix_bwd"):
        # Sources include periodic images and have much shorter CSR segments.
        src = _endpoints(n_edge, n_extended, device, source=True, check=check)
        x = randn(n_extended, dim, c_wide)
        mixer = randn(n_edge, layout.kernel_size)
        channel = randn(c_wide)
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_rotate_mix import (
            _rotate_mix_backward_reference,
            _rotate_mix_reference,
        )

        args = (x, src, wigner, mixer, channel)
        if family == "rotate_mix_fwd":
            return (
                partial(so2_rotate_mix._launch_forward, *args, layout, n_focus),
                partial(_rotate_mix_reference, *args, layout.lmax, n_focus, 1),
            )
        grad_out = randn(n_focus, n_edge, layout.row)

        def rotation_reference() -> _Result:
            gx, gwigner, gm, _ = _rotate_mix_backward_reference(
                grad_out, *args, layout.lmax, n_focus, 1
            )
            nodes = torch.zeros_like(x).index_add_(0, src, gx)
            return nodes, _wigner_blocks(gwigner, layout.lmax), gm

        launch = partial(
            so2_rotate_mix._launch_backward,
            grad_out,
            x,
            *edge_csr(src, n_extended),
            wigner,
            mixer,
            channel,
            layout,
            n_focus,
        )
        return launch, rotation_reference

    dst = _endpoints(n_edge, n_local, device, source=False, check=check)
    if check:
        dst = dst[torch.randperm(n_edge, device=device)]
    x_local = randn(n_edge, n_focus, 3 * layout.lmax + 1, cf)
    alpha = torch.rand(n_edge, n_focus, n_head, device=device, dtype=torch.float32)
    rescale = torch.rand(dim, device=device, dtype=torch.float32) + 0.5
    from deepmd.execution.kernels.device.nv.dpa4.triton.attention.flash_attention import (
        _flash_atten_backward_reference,
        flash_atten_aggregate_reference,
    )

    # Attention consumes the inverse rotation as a view of the forward matrix.
    args = (x_local, wigner.mT, rescale, alpha)
    if family == "flash_fwd":
        return (
            partial(
                flash_atten._launch_forward,
                *args,
                *edge_csr(dst, n_local),
                layout,
                n_focus,
                n_head,
            ),
            partial(
                flash_atten_aggregate_reference,
                *args,
                dst,
                n_local,
                layout.lmax,
                n_head,
            ),
        )
    grad_node = randn(n_local, dim, c_wide)

    def attention_reference() -> _Result:
        gx, gwigner, ga = _flash_atten_backward_reference(
            grad_node, *args, dst, layout.lmax, n_head
        )
        return gx, _wigner_blocks(gwigner, layout.lmax, transposed=True), ga

    return (
        partial(
            flash_atten._launch_backward, grad_node, *args, dst, layout, n_focus, n_head
        ),
        attention_reference,
    )


def _sweep_family(
    family: str,
    key: tuple[int, ...],
    make_probe: Callable[..., _Probe],
    graph: tuple[int, int, int],
    verbose: bool,
) -> LaunchConfig:
    import cuda.tile as ct

    launch, _ = make_probe(*graph, check=False)
    check, reference = make_probe(5, 11, CHECK_EDGES, check=True)
    expected = reference()

    def prepare(tile: int, occupancy: int) -> Callable[[], _Result]:
        install(LaunchConfig(tile, occupancy))
        return launch

    def validate(tile: int, occupancy: int) -> bool:
        install(LaunchConfig(tile, occupancy))
        return launch_matches(check(), expected)

    with _TABLES.trial(family, key) as install:
        config = best_launch(
            family,
            itertools.product(*_CANDIDATES[family]),
            prepare,
            validate,
            (ct.TileCompilerExecutionError, ct.TileCompilerTimeoutError),
            iters=30,
            warmup=8,
            verbose=verbose,
        )
    winner = LaunchConfig(*config)
    register_tile_configs(family, key, winner)
    return winner


def sweep_layout(
    lmax: int | None = None,
    focus_dim: int | None = None,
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
    lmax, focus_dim : int, optional
        Degree and channel width, required for all groups except force assembly.
    n_layers, n_focus, n_head : int
        Mixing depth, focus count and attention head count.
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
    ValueError
        If the requested SO(2) layout is missing or unsupported.
    RuntimeError
        If no candidate of a family passes compilation and numerical validation.
    """
    device = torch.device("cuda")
    so2 = set(families) - {"force_assembly"}
    if so2 and (lmax is None or focus_dim is None):
        raise ValueError("SO(2) sweeps require lmax and focus_dim")
    attention = {"flash_fwd", "flash_bwd"}
    if so2 & attention and not flash_atten.flash_layout_supported(focus_dim, n_head):
        raise ValueError(
            f"Unsupported cuTile attention layout: {focus_dim=}, {n_head=}."
        )
    if so2 - attention and not value_layout_supported(lmax, focus_dim):
        raise ValueError(f"Unsupported cuTile value layout: {lmax=}, {focus_dim=}.")
    winners = {}
    entries: dict[str, dict[tuple[int, ...], LaunchConfig]] = {}
    graph = n_local, n_extended, n_edge
    for family in dict.fromkeys(families):
        if family == "force_assembly":
            key = ()
            probe = partial(_force_probe, device=device)
        else:
            layout = SO2TileLayout(lmax=lmax, focus_dim=focus_dim)
            key = layout.key
            probe = partial(
                _so2_probe, family, layout, n_layers, n_focus, n_head, device=device
            )
        winner = _sweep_family(family, key, probe, graph, verbose)
        winners[family] = winner
        entries[family] = {key: winner}
    if verbose:
        print_table("cutile_config_data.py", entries, _TABLES.builtins)
    return winners


def main() -> None:
    """Measure an explicit cuTile block layout on one CUDA device."""
    parser = sweep_parser(
        "Sweep cuTile DPA4 launch configurations. Only force_assembly can run "
        "without --cf and --lmax.",
        tuple(_CANDIDATES),
        default_edges=_DEFAULT_EDGES,
    )
    args = parser.parse_args()
    families = args.kernels or tuple(_CANDIDATES)
    if set(families) - {"force_assembly"} and (args.lmax is None or args.cf is None):
        parser.error("SO(2) sweeps require both --cf and --lmax")
    if not CUTILE_AVAILABLE:
        parser.error("The cuTile sweep requires cuda.tile.")
    setup_device(parser, args.device)
    sweep_layout(args.lmax, args.cf, n_edge=args.edges, families=families)


if __name__ == "__main__":
    main()
