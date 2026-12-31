# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tune uncovered DPA4 Triton launch configurations for a deployment GPU.

Inference and offline table generation share numerical validation and timing.
A recorded ``None`` retains the default path. Only missing keys require tuning.
"""

from __future__ import (
    annotations,
)

import itertools
import logging
import statistics
from dataclasses import (
    dataclass,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.execution.kernels.dispatch import (
    kernel_target,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.tile_configs import (
    _ROTATE_MIX_FWD_DEFAULT,
    _STACK_FP32_DEFAULT,
    _STACK_GEMM_DEFAULT,
    _TABLES,
    GATE_BMM_MIN_FOCUS_DIM,
    gate_config,
    has_tile_config,
    point_config,
    recompute_config,
    register_tile_configs,
    rotate_mix_bwd_block_key,
    stack_fp32_configs,
)
from deepmd.execution.kernels.dpa4.topology import (
    edge_csr,
)
from deepmd.execution.kernels.launch.autotune import (
    CHECK_EDGES,
    benchmark_launch,
    best_launch,
    block_diagonal_wigner,
    launch_matches,
    relative_peak_error,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
        Sequence,
    )
    from typing import (
        Literal,
    )

__all__ = [
    "INFERENCE_GROUPS",
    "POINTWISE_AXES",
    "SweepResult",
    "SweepShape",
    "collect_model_sweep_specs",
    "saturating_edges",
    "sweep_pointwise",
    "sweep_shape",
    "tune_missing_configs",
]


log = logging.getLogger(__name__)

_BLOCK_M_CANDIDATES = (8, 16, 32, 64)
_WARP_CANDIDATES = (4, 8, 16)
_STAGE_CANDIDATES = (1, 2)
POINTWISE_AXES = (_BLOCK_M_CANDIDATES, _WARP_CANDIDATES, _STAGE_CANDIDATES)

# Edge-block winners never exceed BLOCK_E = 8 on any swept width (the
# per-edge register tile scales with BLOCK_E * C_wide, so larger blocks
# spill first), and every excluded candidate still costs a full Triton
# compilation -- minutes apiece on wide channels at high lmax.
_EDGE_BLOCK_CANDIDATES = tuple(itertools.product((2, 4, 8), (2, 4, 8), (1, 2)))
_ROTATE_FWD_CANDIDATES = (
    (1, 1),
    (1, 2),
    (2, 1),
    _ROTATE_MIX_FWD_DEFAULT,
    (4, 1),
    (4, 2),
    (8, 2),
)
_FP32_GEMM_CANDIDATES = (
    _STACK_GEMM_DEFAULT,
    (64, 64, 32, 4, 3),
    (64, 64, 16, 4, 3),
    (32, 64, 64, 4, 1),
    (64, 32, 64, 4, 2),
    (32, 32, 32, 4, 1),
    (64, 32, 16, 4, 3),
    (128, 32, 32, 4, 2),
    (256, 32, 32, 8, 2),
    (64, 128, 32, 4, 2),
    (64, 128, 32, 4, 3),
    (64, 128, 16, 4, 3),
    (128, 64, 32, 4, 2),
    (128, 64, 16, 4, 3),
    (128, 128, 16, 4, 3),
    (128, 128, 32, 8, 3),
)
_FP16X3_GEMM_CANDIDATES = tuple(
    itertools.product((64, 128), (64, 128), (32, 64), (4, 8), (1, 2, 3))
)
# Whole-op pin candidates used to isolate one fp16x3 kernel during
# validation; the first combination that validates serves as the pin.
_FP16X3_PIN_CANDIDATES = (
    (64, 64, 32, 4, 1),
    (32, 64, 32, 4, 1),
    (64, 64, 64, 4, 1),
    (128, 64, 32, 8, 1),
    (64, 64, 32, 8, 2),
)
# Validated end-to-end error budgets, relative to the fp32 reference error
# on identical data (the fp32 rounding itself grows with the reduction
# width, so absolute thresholds mis-fire at wide shapes).
_FP16X3_TOL_FACTOR = 3.0
_FP16X3_CHECK_EDGES = 8192
# Edge counts at which every candidate's finiteness is re-checked (forward
# and backward), in addition to the accuracy check and the finiteness at the
# main sweep count.  The Triton software pipeliner can miscompile the
# three-``tl.dot`` k-loop into silent NaN at *some* edge counts while
# remaining finite at others -- the affected set shifts with the launch grid,
# so a single-edge-count check does not certify a config for the arbitrary
# edge counts an MD run presents.  This intermediate spread (below the main
# count, which is checked separately) samples the band where the
# miscompilation is launch-grid-sensitive.  ``num_stages == 1`` configs
# (pipeliner off, structurally NaN-free at any edge count) remain in the
# candidate grid because finite sampling cannot eliminate the risk.
_FP16X3_FINITE_EDGES = (4096, 20000, 65537, 131072)

# Route changes require a 3% win over the incumbent schedule.  Candidate
# ranking and stack-route selection use separate 1% margins because they
# encode independent selection policies.
_ROUTE_WIN_SPEEDUP = 1.03

_NEAR_FASTEST_FACTOR = 1.01
_STACK_WIN_SPEEDUP = 1.01

_DEFAULT_EDGES = 650000


def saturating_edges(width: int) -> int:
    """Choose a synthetic edge count for the active GPU.

    Scale the 650000-edge reference workload inversely with channel width
    above 64 channels. The fp16x3 ranking buffers, fp64 reference and
    autograd graphs cost about 160 KB per edge at width 64. The allocation
    estimate targets one third of device memory, with a 20000-edge floor
    on the cap to limit launch overhead. A smaller workload can change
    both timing and the set of edge counts covered by validation.
    """
    edges = _DEFAULT_EDGES * 64 // max(width, 64)
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).total_memory
        bytes_per_edge = 160000 * max(width, 64) // 64
        cap = max(int(total / 3) // bytes_per_edge, 20000)
        if cap < min(edges, 100000):
            log.info(
                "Sweep edge count capped at %d by the device memory budget "
                "(device total %.1f GiB). Timings may include launch overhead.",
                cap,
                total / 2**30,
            )
        edges = min(edges, cap)
    return edges


# Entries returned by one sweep group: family name -> {shape key: entry}.
SweepResult = dict[str, dict[tuple[int, ...], "tuple | None"]]
GemmConfig = tuple[int, int, int, int, int]


# ======================================================================
# Pointwise group (gate / recompute / backward pointwise)
# ======================================================================
def _pointwise_probe(
    family: str, cf: int, lmax: int, n_focus: int, n_edge: int, device: torch.device
) -> tuple[
    Callable[..., None],
    Callable[[], tuple[torch.Tensor, ...]],
    tuple[torch.Tensor, ...],
]:
    """Bind one gate launch, its eager reference and the buffers it writes."""
    import triton

    from .gated_activation import (
        _apply_gate,
        _launch_point,
        _stack_gate_kernel,
        _stack_point_bwd_reference,
        _stack_recompute_kernel,
    )

    row = (3 * lmax + 1) * cf
    m0 = (lmax + 1) * cf
    use_bmm = cf >= GATE_BMM_MIN_FOCUS_DIM
    train = family == "point_train"
    dtype = torch.bfloat16 if train else torch.float32
    randn = partial(torch.randn, device=device, dtype=dtype)
    z = randn(1, n_focus, n_edge, row)
    gw = randn(1, n_focus, cf, lmax * cf) * 0.05
    sig = torch.rand(n_focus, n_edge, lmax * cf, device=device, dtype=torch.float32)

    def projection() -> torch.Tensor:
        return torch.sigmoid(torch.bmm(z[0, :, :, :cf].float(), gw[0].float()))

    if family == "recompute":

        def recompute(bm: int, warps: int, stages: int) -> None:
            _stack_recompute_kernel[(triton.cdiv(n_edge, bm), n_focus)](
                z,
                gw,
                sig,
                n_edge,
                0,
                L=lmax,
                CF=cf,
                BLOCK_M=bm,
                num_warps=warps,
                num_stages=stages,
            )

        return recompute, lambda: (projection(),), (sig,)

    if family == "gate":
        u = randn(n_focus, n_edge, row)
        v = torch.empty_like(u)

        def gate(bm: int, warps: int, stages: int) -> None:
            _stack_gate_kernel[(triton.cdiv(n_edge, bm), n_focus)](
                u,
                z,
                gw,
                v,
                sig,
                n_edge,
                0,
                L=lmax,
                CF=cf,
                SIG_IN=use_bmm,
                BLOCK_M=bm,
                num_warps=warps,
                num_stages=stages,
            )

        def forward_reference() -> tuple[torch.Tensor, ...]:
            gates = sig if use_bmm else projection()
            activation = _apply_gate(z[0], z[0, :, :, :cf].sigmoid(), gates)
            value = (u + activation)[:, :, :m0]
            return (value,) if use_bmm else (value, gates)

        outputs = (v[:, :, :m0],) if use_bmm else (v[:, :, :m0], sig)
        return gate, forward_reference, outputs

    # Training stores the gate-gradient contribution and recovers the input
    # from the residual. Inference emits the contribution only for wide gates.
    grad = randn(n_focus, n_edge, row)
    u = torch.randn_like(grad) if train else None
    v = torch.empty_like(grad) if train else None
    gwt = gw.transpose(2, 3).contiguous()
    gz = torch.empty_like(grad)
    store = train or use_bmm
    glogit = torch.empty_like(sig, dtype=dtype) if store else sig
    recompute_sigmoid = train and not use_bmm

    def backward(bm: int, warps: int, stages: int) -> None:
        _launch_point(
            grad,
            z,
            sig,
            gwt,
            gz,
            glogit,
            n_edge,
            0,
            lmax=lmax,
            focus_dim=cf,
            n_focus=n_focus,
            use_bmm=use_bmm,
            config=(bm, warps, stages),
            store_logit=store,
            recompute_sigmoid=recompute_sigmoid,
            layer_output=u,
            layer_input=v,
        )

    def backward_reference() -> tuple[torch.Tensor, ...]:
        scalar = z[0, :, :, :cf].float().sigmoid()
        gates = projection() if recompute_sigmoid else sig
        # A wide gate leaves the logit contraction to a separate matrix product.
        weight = torch.zeros_like(gwt[0]) if use_bmm else gwt[0]
        dz, dq = _stack_point_bwd_reference(
            grad.float(), z[0].float(), weight.float(), scalar, gates
        )
        if train:
            return dz, dq, u.float() - _apply_gate(z[0].float(), scalar, gates)
        return (dz, dq) if store else (dz,)

    outputs = (gz, glogit) if store else (gz,)
    return backward, backward_reference, (*outputs, v) if train else outputs


def sweep_pointwise(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
    families: tuple[str, ...] | None = None,
) -> SweepResult:
    """Sweep the gate / recompute / backward-pointwise launch triples.

    Parameters
    ----------
    cf : int
        Per-focus channel width ``Cf``.
    lmax : int
        Maximum spherical harmonic degree.
    n_focus : int
        Focus count on the batch axis of the launch grid.
    n_edge : int
        Edge count of the synthetic tensors.
    device : torch.device or str
        CUDA device to sweep on.
    families : tuple of str, optional
        Limit the sweep to missing inference families, or select
        ``point_train`` to measure bfloat16 input recovery and logit storage.

    Returns
    -------
    SweepResult
        Entries for ``gate``, ``point`` and (below the bmm regime)
        ``recompute`` under ``(cf, lmax)``, or the selected training entry.
    """
    import triton

    device = torch.device(device)
    if n_edge is None:
        n_edge = saturating_edges(cf)

    def sweep(family: str) -> tuple[int, ...]:
        launch, _, _ = _pointwise_probe(family, cf, lmax, n_focus, n_edge, device)
        check, reference, outputs = _pointwise_probe(
            family, cf, lmax, n_focus, CHECK_EDGES, device
        )
        expected = reference()

        def validate(bm: int, warps: int, stages: int) -> bool:
            for output in outputs:
                output.fill_(float("nan"))
            check(bm, warps, stages)
            return launch_matches(outputs, expected)

        blocks, warps, stages = POINTWISE_AXES
        if family == "point_train":
            warps = (2, *warps)
        return best_launch(
            family,
            itertools.product(blocks, warps, stages),
            lambda bm, w, s: partial(launch, bm, w, s),
            validate,
            (triton.runtime.errors.OutOfResources,),
        )

    result: SweepResult = {}
    if families is None:
        families = ("gate", "recompute", "point")
    for family in families:
        if family == "recompute" and cf >= GATE_BMM_MIN_FOCUS_DIM:
            continue
        result[family] = {(cf, lmax): sweep(family)}
    return result


def sweep_point_recompute(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep fused sigmoid recomputation against the tuned separate path.

    Parameters
    ----------
    cf : int
        Per-focus channel width ``Cf``.
    lmax : int
        Maximum spherical harmonic degree.
    n_focus : int
        Focus count of the synthetic tensors.
    n_edge : int or None
        Edge count; ``None`` selects a width-scaled saturating count.
    device : torch.device or str
        CUDA device used for the sweep.

    Returns
    -------
    SweepResult
        A single ``point_recompute`` win-list entry under ``(cf, lmax)``.
    """
    import triton

    from .gated_activation import (
        _launch_stack_point_backward,
    )

    device = torch.device(device)
    if n_edge is None:
        n_edge = saturating_edges(cf)
    row = (3 * lmax + 1) * cf
    gate_width = lmax * cf
    use_bmm = cf >= GATE_BMM_MIN_FOCUS_DIM

    z_all = torch.randn(1, n_focus, n_edge, row, device=device)
    gw_all = torch.randn(1, n_focus, cf, gate_width, device=device) * 0.05
    gwt_all = gw_all.transpose(2, 3).contiguous()
    sig = torch.empty(n_focus, n_edge, gate_width, device=device, dtype=torch.float32)
    grad = torch.randn(n_focus, n_edge, row, device=device)
    gz = torch.empty_like(grad)
    glogit = torch.empty_like(sig) if use_bmm else sig

    recompute = recompute_config(cf, lmax)

    def launch_point(config: tuple[int, int, int], *, fused: bool) -> None:
        _launch_stack_point_backward(
            grad,
            z_all,
            gw_all,
            gwt_all,
            sig,
            gz,
            glogit,
            n_edge,
            0,
            lmax=lmax,
            focus_dim=cf,
            n_focus=n_focus,
            use_bmm=use_bmm,
            schedule=(fused, config, recompute),
            store_logit=use_bmm,
        )

    launch_separate = partial(launch_point, point_config(cf, lmax), fused=False)
    launch_separate()
    torch.cuda.synchronize()
    gz_reference = gz.clone()
    glogit_reference = glogit.clone() if use_bmm else None
    separate_ms = statistics.median(benchmark_launch(launch_separate) for _ in range(3))

    ranked: list[tuple[float, tuple[int, int, int]]] = []
    for config in itertools.product(*POINTWISE_AXES):
        bm, warps, stages = config
        try:
            launch_point(config, fused=True)
            torch.cuda.synchronize()
            errors = [relative_peak_error(gz, gz_reference)]
            if glogit_reference is not None:
                errors.append(relative_peak_error(glogit, glogit_reference))
            if not all(err <= 5e-6 for err in errors):
                log.debug(
                    f"  BM={bm:3d} warps={warps:2d} stages={stages}: "
                    f"validation failed {errors}"
                )
                continue
            elapsed = statistics.median(
                benchmark_launch(lambda config=config: launch_point(config, fused=True))
                for _ in range(3)
            )
        except triton.runtime.errors.OutOfResources:
            log.debug(
                f"  BM={bm:3d} warps={warps:2d} stages={stages}: out of resources"
            )
            continue
        ranked.append((elapsed, config))
        log.debug(
            f"  BM={bm:3d} warps={warps:2d} stages={stages}: "
            f"{elapsed:8.3f} ms ({separate_ms / elapsed:.3f}x)"
        )

    ranked.sort()
    winner = None
    if ranked:
        fastest_ms = ranked[0][0]
        near_fastest = [
            (elapsed, config)
            for elapsed, config in ranked
            if elapsed <= fastest_ms * _NEAR_FASTEST_FACTOR
        ]
        selected_ms, selected = min(
            near_fastest, key=lambda item: (item[1][2], item[0])
        )
        if separate_ms / selected_ms >= _ROUTE_WIN_SPEEDUP:
            winner = selected
    log.debug(
        f"BEST point_recompute[({cf}, {lmax})] = {winner}  # separate "
        f"{separate_ms:.3f} ms"
    )
    return {"point_recompute": {(cf, lmax): winner}}


# ======================================================================
# Rotate+mix forward
# ======================================================================
def sweep_rotate_fwd(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the rotate+mix forward ``(num_warps, num_stages)`` pair.

    Returns the ``rotate_mix_fwd`` entry under the key
    ``(n_focus * cf, lmax)``. ``None`` retains the default launch.
    """
    import triton

    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        compact_degree_kernel_size,
    )

    from .so2_rotate_mix import (
        _rotate_mix_fwd_kernel,
        _rotate_mix_reference,
    )

    device = torch.device(device)
    c_wide = n_focus * cf
    if n_edge is None:
        n_edge = saturating_edges(c_wide)
    row = (3 * lmax + 1) * cf
    n_nodes = max(n_edge // 128, 1)

    x = torch.randn(n_nodes, (lmax + 1) ** 2, c_wide, device=device)
    src = torch.randint(0, n_nodes, (n_edge,), device=device)
    wigner = block_diagonal_wigner(n_edge, lmax, device)
    kc = torch.randn(n_edge, compact_degree_kernel_size(lmax, 1), device=device)
    cb = torch.randn(1, c_wide, device=device)
    u = torch.empty(n_focus, n_edge, row, device=device, dtype=torch.float32)

    def launch(warps: int, stages: int) -> None:
        _rotate_mix_fwd_kernel[(n_edge,)](
            x,
            src,
            wigner,
            kc,
            cb,
            u,
            n_edge,
            x.stride(0),
            x.stride(1),
            *wigner.stride(),
            L=lmax,
            CF=cf,
            CW=c_wide,
            BC=triton.next_power_of_2(c_wide),
            RANK=1,
            KCW=kc.shape[1],
            PACKED=False,
            num_warps=warps,
            num_stages=stages,
        )

    check_edges = min(n_edge, CHECK_EDGES)
    expected = _rotate_mix_reference(
        x,
        src[:check_edges],
        wigner[:check_edges],
        kc[:check_edges],
        cb,
        lmax,
        n_focus,
        1,
    )

    def validate(warps: int, stages: int) -> bool:
        u[:, :check_edges].fill_(float("nan"))
        launch(warps, stages)
        return launch_matches(u[:, :check_edges], expected)

    best_cfg = best_launch(
        "rotate_mix_fwd",
        _ROTATE_FWD_CANDIDATES,
        lambda w, s: partial(launch, w, s),
        validate,
        (triton.runtime.errors.OutOfResources,),
    )
    entry = None if best_cfg == _ROTATE_MIX_FWD_DEFAULT else best_cfg
    return {"rotate_mix_fwd": {(c_wide, lmax): entry}}


# ======================================================================
# Edge-block backward groups (win lists against the per-edge kernels)
# ======================================================================
def _win_list_entry(
    family: str, key: tuple[int, ...], best: tuple[float, tuple] | None, base_ms: float
) -> tuple | None:
    """Select a block launch when it reaches the route speedup threshold."""
    if best is None:
        log.debug(f"BEST {family}[{key}]: no valid candidate; keep the per-edge kernel")
        return None
    speedup = base_ms / best[0]
    verdict = "RECORD" if speedup >= _ROUTE_WIN_SPEEDUP else "keep the per-edge kernel"
    log.debug(
        f"BEST {family}[{key}] = {best[1]}  # {best[0]:.3f} ms vs per-edge "
        f"{base_ms:.3f} ms ({speedup:.2f}x) -> {verdict}"
    )
    return best[1] if speedup >= _ROUTE_WIN_SPEEDUP else None


def _best_edge_block(
    prepare: Callable[[tuple[int, int, int]], Callable[[], tuple[torch.Tensor, ...]]],
    reference: tuple[torch.Tensor, ...],
    candidates: Iterable[tuple[int, int, int]],
) -> tuple[float, tuple[int, int, int]] | None:
    """Validate each block against the per-edge result before timing it."""
    import triton

    best = None
    for cfg in candidates:
        launch = prepare(cfg)
        try:
            outputs = launch()
            if not launch_matches(outputs, reference):
                continue
            ms = benchmark_launch(launch, iters=8)
        except triton.runtime.errors.OutOfResources:
            continue
        if best is None or ms < best[0]:
            best = (ms, cfg)
            log.debug(
                f"  BE={cfg[0]:3d} warps={cfg[1]} stages={cfg[2]}: {ms:8.3f} ms  <-"
            )
    return best


def sweep_rotate_bwd(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    rank: int = 1,
    candidates: Iterable[tuple[int, int, int]] = _EDGE_BLOCK_CANDIDATES,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the edge-block rotate+mix backward against the per-edge kernel.

    Returns the ``rotate_mix_bwd_block`` win-list entry under the key
    ``(n_focus * cf, lmax)`` or ``(n_focus * cf, lmax, rank)`` for ranks
    outside the shape key's coverage. ``candidates`` names the
    ``(BLOCK_E, num_warps, num_stages)`` configurations to time and defaults to
    the whole grid; a narrowed list re-judges a recorded entry without paying
    for the grid again.
    """
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        compact_degree_kernel_size,
    )

    from .so2_rotate_mix import (
        _rotate_mix_bwd_op,
    )

    device = torch.device(device)
    c_wide = n_focus * cf
    if n_edge is None:
        n_edge = saturating_edges(c_wide)
    dim = (lmax + 1) ** 2
    row = (3 * lmax + 1) * cf
    n_nodes = max(n_edge // 128, 1)

    grad_u = torch.randn(n_focus, n_edge, row, device=device)
    x = torch.randn(n_nodes, dim, c_wide, device=device)
    src = torch.randint(0, n_nodes, (n_edge,), device=device)
    wigner = block_diagonal_wigner(n_edge, lmax, device)
    if rank == 0:
        kc = torch.randn(n_edge, lmax + 1, c_wide, device=device)
        cb = torch.randn(1, c_wide, device=device)
    else:
        width = compact_degree_kernel_size(lmax, 1) * rank
        kc = torch.randn(n_edge, width, device=device)
        cb = torch.randn(rank, c_wide, device=device)

    family = "rotate_mix_bwd_block"
    key = rotate_mix_bwd_block_key(c_wide, lmax, rank)
    launch = partial(
        _rotate_mix_bwd_op,
        grad_u,
        x,
        src,
        *edge_csr(src, n_nodes),
        wigner,
        kc,
        cb,
        lmax,
        n_focus,
        rank,
    )

    # Pin the per-edge baseline even when remeasuring a built-in block win.
    with _TABLES.trial(family, key, device) as install:
        install(None)
        reference = launch()
        base_ms = benchmark_launch(launch, iters=8)

        def prepare(
            config: tuple[int, int, int],
        ) -> Callable[[], tuple[torch.Tensor, ...]]:
            install(config)
            return launch

        best = _best_edge_block(prepare, reference, candidates)
    return {family: {key: _win_list_entry(family, key, best, base_ms)}}


def sweep_flash_bwd(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_head: int = 1,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the per-edge and edge-block flash-attention backward launches.

    Returns the ``flash_bwd_block`` win-list entry under the key
    ``(n_focus * cf, lmax)``.  The production per-edge winner is also returned
    as ``flash_bwd_edge`` so AOT freeze does not tune on its tiny trace sample.
    ``n_head`` only specializes the kernel binary through a ``constexpr``; the
    winning schedule is shared across head counts of the same width.
    """
    import triton

    from .flash_atten import (
        _launch_backward,
    )

    device = torch.device(device)
    c_wide = n_focus * cf
    if n_edge is None:
        n_edge = saturating_edges(c_wide)
    dim = (lmax + 1) ** 2
    reduced_dim = 3 * lmax + 1
    n_nodes = max(n_edge // 128, 1)

    grad_pre_gate = torch.randn(n_nodes, dim, c_wide, device=device)
    x_local = torch.randn(n_edge, n_focus, reduced_dim, cf, device=device)
    wigner_dt = block_diagonal_wigner(n_edge, lmax, device)
    rescale = torch.rand(dim, device=device, dtype=torch.float32) + 0.5
    alpha = torch.rand(n_edge, n_focus, n_head, device=device, dtype=torch.float32)
    dst = torch.randint(0, n_nodes, (n_edge,), device=device)
    launch = partial(
        _launch_backward,
        grad_pre_gate,
        x_local,
        wigner_dt,
        rescale,
        alpha,
        dst,
        lmax,
        n_head,
    )
    reference = launch()
    edge_ranked: list[tuple[float, tuple[int, int]]] = []
    for edge_cfg in itertools.product((1, 2, 4), (1, 2)):
        launch_edge = partial(launch, edge_cfg=edge_cfg)
        try:
            outputs = launch_edge()
            if not launch_matches(outputs, reference):
                continue
            elapsed = statistics.median(
                benchmark_launch(launch_edge, iters=8) for _ in range(3)
            )
        except triton.runtime.errors.OutOfResources:
            continue
        log.debug(f"  edge warps={edge_cfg[0]} stages={edge_cfg[1]}: {elapsed:8.3f} ms")
        edge_ranked.append((elapsed, edge_cfg))
    if not edge_ranked:
        raise RuntimeError(
            f"no valid per-edge flash backward launch for {(c_wide, lmax)}"
        )
    edge_ranked.sort()
    fastest_ms = edge_ranked[0][0]
    near_fastest = [
        (elapsed, config)
        for elapsed, config in edge_ranked
        if elapsed <= fastest_ms * _NEAR_FASTEST_FACTOR
    ]
    base_ms, edge_winner = min(near_fastest, key=lambda item: (item[1][0], item[1][1]))
    log.debug(
        f"BEST flash_bwd_edge[{(c_wide, lmax)}] = {edge_winner}  # {base_ms:.3f} ms"
    )

    best = _best_edge_block(
        lambda cfg: partial(launch, block_cfg=cfg), reference, _EDGE_BLOCK_CANDIDATES
    )
    key = (c_wide, lmax)
    return {
        "flash_bwd_edge": {key: edge_winner},
        "flash_bwd_block": {
            key: _win_list_entry("flash_bwd_block", key, best, base_ms)
        },
    }


# ======================================================================
# IEEE-fp32 mixing-stack GEMMs
# ======================================================================
def _select_fp32_config(
    name: str,
    launch: Callable[[GemmConfig], None],
    candidates: tuple[GemmConfig, ...],
) -> GemmConfig:
    """Return a repeat-timed winner from a prefiltered GEMM shortlist."""
    import triton

    for _ in range(20):
        launch(_STACK_GEMM_DEFAULT)
    torch.cuda.synchronize()

    ranked: list[tuple[float, GemmConfig]] = []
    for config in candidates:
        try:
            ranked.append(
                (
                    benchmark_launch(lambda config=config: launch(config), iters=6),
                    config,
                )
            )
        except triton.runtime.errors.OutOfResources:
            continue
    if not ranked:
        raise RuntimeError(f"no launchable IEEE-fp32 GEMM candidate for {name}")
    ranked.sort()

    finalists = list(dict.fromkeys([config for _ms, config in ranked[:5]]))
    if _STACK_GEMM_DEFAULT not in finalists:
        finalists.append(_STACK_GEMM_DEFAULT)
    samples: dict[GemmConfig, list[float]] = {config: [] for config in finalists}
    for shift in range(3):
        ordered = finalists[shift:] + finalists[:shift]
        for config in ordered:
            samples[config].append(
                benchmark_launch(lambda config=config: launch(config), iters=20)
            )
    final = sorted(
        (statistics.median(times), config) for config, times in samples.items()
    )
    default_ms = next(ms for ms, config in final if config == _STACK_GEMM_DEFAULT)
    for ms, config in final:
        log.debug(
            f"  {name} {config}: {ms:8.3f} ms ({default_ms / ms:.3f}x vs default)"
        )
    best_ms, best_config = final[0]
    if default_ms / best_ms < _STACK_WIN_SPEEDUP:
        best_ms, best_config = default_ms, _STACK_GEMM_DEFAULT
    log.debug(f"BEST {name} = {best_config}  # {best_ms:.3f} ms")
    return best_config


def sweep_fp32(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
    parity: bool = False,
    n_layers: int = 3,
    apply_alpha: bool = True,
) -> SweepResult:
    """Sweep the three IEEE-fp32 mixing-stack GEMM configurations.

    With ``parity`` the sweep covers the reflection-preserving weights, whose
    ``|m| = 1`` blocks are half as wide, and returns the result under
    ``stack_fp32_parity``.

    The benchmark reproduces the production launch mix of an
    ``n_layers``-layer stack for each slot: ``n_layers - 1`` gated-layer
    launches plus one identity-layer launch in forward, and one final plus
    ``n_layers - 1`` gated-layer launches in backward.  The gated and the
    identity launches differ in their epilogues, so the layer count sets the
    weight of each variant in the timed mix.  The selected tuple is checked
    end to end against the conservative fallback before it is registered.
    """
    from .so2_stack import (
        _launch_bwd,
        _launch_m0,
        _launch_m1,
        _mixing_stack_bwd_op,
        _mixing_stack_op,
    )

    device = torch.device(device)
    if n_layers < 2:
        raise ValueError(
            f"the fused mixing stack needs at least 2 layers, got n_layers={n_layers}"
        )
    if n_edge is None:
        n_edge = saturating_edges(cf)
    n_gated = n_layers - 1
    m0 = (lmax + 1) * cf
    m1 = (1 if parity else 2) * lmax * cf
    row = (3 * lmax + 1) * cf
    gate_width = lmax * cf

    u0 = torch.randn(n_focus, n_edge, row, device=device)
    alpha = torch.rand(n_edge, n_focus, device=device, dtype=torch.float32) + 0.1
    w0_all = torch.randn(n_layers, n_focus, m0, m0, device=device) * 0.2
    w1_all = torch.randn(n_layers, n_focus, m1, m1, device=device) * 0.2
    w0t_all = w0_all.transpose(2, 3).contiguous()
    w1t_all = w1_all.transpose(2, 3).contiguous()
    gw_all = torch.randn(n_gated, n_focus, cf, gate_width, device=device) * 0.3
    gwt_all = gw_all.transpose(2, 3).contiguous()
    z_all = torch.empty(
        n_gated, n_focus, n_edge, row, device=device, dtype=torch.float32
    )
    focus_out = torch.empty_like(u0)
    edge_out = torch.empty(n_edge, n_focus, row, device=device, dtype=torch.float32)
    sig = torch.rand(n_focus, n_edge, gate_width, device=device, dtype=torch.float32)
    grad_edge = torch.randn(n_edge, n_focus, row, device=device)
    grad_focus = torch.randn_like(u0)
    residual = torch.randn_like(u0)
    grad_u = torch.empty_like(u0)

    def launch_m0(config: GemmConfig) -> None:
        for layer in range(n_layers):
            final = layer == n_gated
            _launch_m0(
                u0,
                w0_all,
                alpha,
                edge_out if final else z_all,
                layer,
                lmax,
                cf,
                config,
                final=final,
                apply_alpha=final and apply_alpha,
            )

    def launch_m1(config: GemmConfig) -> None:
        for layer in range(n_layers):
            final = layer == n_gated
            _launch_m1(
                u0,
                w1_all,
                sig,
                alpha,
                edge_out if final else focus_out,
                z_all,
                layer,
                lmax,
                cf,
                config,
                final=final,
                apply_alpha=final and apply_alpha,
            )

    def launch_bwd(config: GemmConfig) -> None:
        for layer in reversed(range(n_layers)):
            final = layer == n_gated
            _launch_bwd(
                grad_edge if final else grad_focus,
                grad_edge if final else residual,
                w0t_all,
                w1t_all,
                alpha,
                grad_u,
                layer,
                lmax,
                cf,
                config,
                final=final,
                apply_alpha=final and apply_alpha,
            )

    m0_candidates = tuple(
        config for config in _FP32_GEMM_CANDIDATES if m0 % config[2] == 0
    )
    m1_candidates = tuple(
        config for config in _FP32_GEMM_CANDIDATES if m1 % config[2] == 0
    )
    bwd_candidates = tuple(config for config in m0_candidates if m1 % config[2] == 0)
    configs = (
        _select_fp32_config("stack fp32 forward m0", launch_m0, m0_candidates),
        _select_fp32_config("stack fp32 forward |m|=1", launch_m1, m1_candidates),
        _select_fp32_config("stack fp32 backward", launch_bwd, bwd_candidates),
    )

    key = (cf, lmax)

    family = "stack_fp32_parity" if parity else "stack_fp32"
    n_check = min(n_edge, 4096)
    u_check = u0[:, :n_check].contiguous()
    alpha_check = alpha[:n_check].contiguous()
    grad_check = grad_edge[:n_check].contiguous()

    def evaluate() -> tuple[torch.Tensor, ...]:
        x, z, u = _mixing_stack_op(
            u_check, alpha_check, w0_all, w1_all, gw_all, lmax, cf, True
        )
        gu, ga, *_ = _mixing_stack_bwd_op(
            grad_check,
            x,
            z,
            u,
            alpha_check,
            w0t_all,
            w1t_all,
            gw_all,
            gwt_all,
            lmax,
            cf,
            True,
        )
        return x, z, gu, ga

    with _TABLES.trial(family, key, device) as install:
        install(_STACK_FP32_DEFAULT)
        reference = evaluate()
        install(configs)
        outputs = evaluate()
    errors = tuple(
        relative_peak_error(actual, expected)
        for actual, expected in zip(outputs, reference, strict=True)
    )
    if not all(error <= 5e-6 for error in errors):
        raise RuntimeError(
            f"IEEE-fp32 stack config validation failed for key {key}: "
            f"relative errors {errors}"
        )
    log.debug(f"BEST {family}[{key}] = {configs}  # errors {errors}")
    return {family: {key: configs}}


def sweep_m0_gate(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the fused fp32 m0-GEMM and forward-gate schedule.

    Parameters
    ----------
    cf : int
        Per-focus channel width ``Cf``.
    lmax : int
        Maximum spherical harmonic degree.
    n_focus : int
        Focus count of the synthetic tensors.
    n_edge : int or None
        Edge count; ``None`` selects a width-scaled saturating count.
    device : torch.device or str
        CUDA device used for the sweep.

    Returns
    -------
    SweepResult
        One ``stack_m0_gate`` win-list entry under ``(cf, lmax)``.
    """
    import triton

    from .gated_activation import (
        _launch_gate,
    )
    from .so2_stack import (
        _launch_m0,
        _launch_m0_gate,
    )

    device = torch.device(device)
    if n_edge is None:
        n_edge = saturating_edges(cf)
    row = (3 * lmax + 1) * cf
    m0 = (lmax + 1) * cf
    gate_width = lmax * cf

    u = torch.randn(n_focus, n_edge, row, device=device)
    w0 = torch.randn(1, n_focus, m0, m0, device=device) * 0.2
    gw = torch.randn(1, n_focus, cf, gate_width, device=device) * 0.05
    z = torch.empty(1, n_focus, n_edge, row, device=device, dtype=torch.float32)
    v = torch.empty_like(u)
    sig = torch.empty(n_focus, n_edge, gate_width, device=device, dtype=torch.float32)
    m0_cfg = stack_fp32_configs(cf, lmax)[0]
    gate_cfg = gate_config(cf, lmax)

    def launch_separate() -> None:
        _launch_m0(u, w0, u, z, 0, lmax, cf, m0_cfg, final=False, apply_alpha=False)
        _launch_gate(u, z, gw, v, sig, 0, lmax, cf, gate_cfg)

    launch_separate()
    torch.cuda.synchronize()
    references = (z[0, :, :, :m0].clone(), v[:, :, :m0].clone(), sig.clone())
    separate_ms = statistics.median(benchmark_launch(launch_separate) for _ in range(3))

    block_k = 32 if m0 % 32 == 0 else 16
    ranked: list[tuple[float, tuple[int, int, int, int]]] = []
    for bm, warps in itertools.product(_BLOCK_M_CANDIDATES, (4, 8)):
        config = (bm, block_k, warps, 1)

        launch = partial(_launch_m0_gate, u, w0, gw, v, z, sig, 0, lmax, cf, config)
        try:
            launch()
            outputs = (z[0, :, :, :m0], v[:, :, :m0], sig)
            if not launch_matches(outputs, references):
                continue
            elapsed = statistics.median(benchmark_launch(launch) for _ in range(3))
        except triton.runtime.errors.OutOfResources:
            continue
        ranked.append((elapsed, config))
        log.debug(f"  {config}: {elapsed:8.3f} ms ({separate_ms / elapsed:.3f}x)")

    ranked.sort()
    winner = None
    if ranked and separate_ms / ranked[0][0] >= _ROUTE_WIN_SPEEDUP:
        winner = ranked[0][1]
    log.debug(
        f"BEST stack_m0_gate[{(cf, lmax)}] = {winner}  # separate {separate_ms:.3f} ms"
    )
    return {"stack_m0_gate": {(cf, lmax): winner}}


# ======================================================================
# fp16x3 mixing-stack GEMMs (fp64-validated)
# ======================================================================
@torch.enable_grad()
def sweep_fp16x3(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
    parity: bool = False,
    n_layers: int = 3,
    apply_alpha: bool = True,
) -> SweepResult:
    """Sweep and validate the four fp16x3 stack GEMM configurations.

    Reflection-preserving ``|m| = 1`` blocks have half the width and launch
    over two sign tiles. Their decisions belong to ``stack_fp16x3_parity``.

    Rank each kernel separately, validate the combined schedule against fp64,
    and keep fp32 unless the validated stack clears the speedup threshold.
    """
    import triton

    from .so2_stack import (
        _mixing_stack_bwd_op,
        _mixing_stack_op,
        _mixing_stack_reference,
    )
    from .so2_stack_fp16x3 import (
        _launch_bwd,
        _launch_m0,
        _launch_m1,
        _mixing_stack_fp16x3_bwd_op,
        _mixing_stack_fp16x3_op,
        _split_fp16,
    )

    device = torch.device(device)
    if n_edge is None:
        n_edge = saturating_edges(cf)
    if n_layers < 2:
        raise ValueError(
            f"the fused mixing stack needs at least 2 layers, got n_layers={n_layers}"
        )
    m0 = (lmax + 1) * cf
    half = lmax * cf
    row = (3 * lmax + 1) * cf

    u0 = torch.randn(n_focus, n_edge, row, device=device)
    alpha = torch.rand(n_edge, n_focus, device=device, dtype=torch.float32) + 0.1
    w0_all = torch.randn(n_layers, n_focus, m0, m0, device=device) * 0.2
    block_u = torch.randn(n_layers, n_focus, half, half, device=device) * 0.2
    if parity:
        # Reflection-preserving weights keep a single W_u block that both signs
        # of the |m| = 1 pair share.
        w1_all = block_u.contiguous()
    else:
        block_v = torch.randn(n_layers, n_focus, half, half, device=device) * 0.2
        # The |m| = 1 weight carries the [[U, V], [-V, U]] complex structure of
        # SO2Linear so the synthetic stack matches the production operator.
        w1_all = torch.cat(
            [
                torch.cat([block_u, block_v], dim=3),
                torch.cat([-block_v, block_u], dim=3),
            ],
            dim=2,
        ).contiguous()
    gw_all = torch.randn(n_layers - 1, n_focus, cf, half, device=device) * 0.3
    w0 = _split_fp16(w0_all)
    w1 = _split_fp16(w1_all)
    w0t = w0_all.transpose(2, 3).contiguous()
    w1t = w1_all.transpose(2, 3).contiguous()
    gwt_all = gw_all.transpose(2, 3).contiguous()
    w0t_split = _split_fp16(w0t)
    w1t_split = _split_fp16(w1t)
    z_all = torch.empty(
        n_layers - 1, n_focus, n_edge, row, device=device, dtype=torch.float32
    )
    out = torch.empty_like(u0)
    sig = torch.full((n_focus, n_edge, half), 0.5, device=device, dtype=torch.float32)
    gz = torch.randn(n_focus, n_edge, row, device=device)
    g_res = torch.randn(n_focus, n_edge, row, device=device)
    gu = torch.empty_like(u0)

    # Standalone rankings measure a gated layer without focus competition.
    forward_m0 = partial(_launch_m0, u0, w0, alpha, z_all, 0, lmax, cf)
    forward_m1 = partial(_launch_m1, u0, w1, sig, alpha, out, z_all, 0, lmax, cf)
    backward_m0 = partial(
        _launch_bwd, gz, g_res, w0t_split, alpha, gu, 0, lmax, cf, is_m1=False
    )
    backward_m1 = partial(
        _launch_bwd, gz, g_res, w1t_split, alpha, gu, 0, lmax, cf, is_m1=True
    )
    launchers = (forward_m0, forward_m1, backward_m0, backward_m1)
    names = ("forward m0", "forward |m|=1", "backward m0", "backward |m|=1")

    # === Step 1. Rank every candidate per kernel by standalone time ===
    ranked: list[list[tuple[float, GemmConfig]]] = []
    for launch in launchers:
        results = []
        for cfg in _FP16X3_GEMM_CANDIDATES:
            try:
                run = partial(launch, cfg, final=False, apply_alpha=False)
                ms = benchmark_launch(run, iters=10)
            except triton.runtime.errors.OutOfResources:
                continue
            results.append((ms, cfg))
        results.sort()
        ranked.append(results)

    # === Step 2. Check the stack and both differentiable inputs against fp64 ===
    # Launch keys are shared by blocks with and without focus competition.
    # Exercise the competition derivative even for a single-focus workload.
    n_check = min(_FP16X3_CHECK_EDGES, n_edge)
    u0_ref = u0[:, :n_check].double().requires_grad_(True)
    alpha_ref = alpha[:n_check].double().requires_grad_(True)
    x_ref, _, _ = _mixing_stack_reference(
        u0_ref,
        alpha_ref,
        w0_all.double(),
        w1_all.double(),
        gw_all.double(),
        lmax,
        cf,
        True,
    )
    truth_x = x_ref.detach().float()
    grad_seed = torch.randn(n_check, n_focus, row, device=device)
    gu_ref, ga_ref = torch.autograd.grad(x_ref, [u0_ref, alpha_ref], grad_seed.double())
    gu_ref, ga_ref = gu_ref.float(), ga_ref.float()
    grad_pad = torch.zeros(n_edge, n_focus, row, device=device, dtype=torch.float32)
    grad_pad[:n_check] = grad_seed

    # Pre-built inputs for the cross-edge-count finiteness check (see
    # ``_FP16X3_FINITE_EDGES``).  Weights are edge-count independent, so only
    # the activation and the backward seed are rebuilt per count; counts at or
    # above the main sweep count are covered by the full-size run.
    finite_edges = [m for m in _FP16X3_FINITE_EDGES if m < n_edge]
    finite_inputs = [
        (
            torch.randn(n_focus, m, row, device=device),
            torch.rand(m, n_focus, device=device, dtype=torch.float32) + 0.1,
            torch.randn(m, n_focus, row, device=device),
        )
        for m in finite_edges
    ]

    fp32 = (_mixing_stack_op, _mixing_stack_bwd_op)
    fp16x3 = (_mixing_stack_fp16x3_op, _mixing_stack_fp16x3_bwd_op)

    def evaluate(
        operators: tuple[Callable, Callable],
        features: torch.Tensor,
        weights: torch.Tensor,
        seed: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # A CUDA autograd worker has a different context from the tuning
        # thread. Dispatch both operators here so they see the same trial.
        forward, backward = operators
        saved = forward(features, weights, w0_all, w1_all, gw_all, lmax, cf, True)
        gu, ga = backward(
            seed, *saved, weights, w0t, w1t, gw_all, gwt_all, lmax, cf, True
        )
        return saved[0], saved[1], gu, ga

    def errors(outputs: tuple[torch.Tensor, ...]) -> tuple[float, float, float]:
        y, _, gu, ga = outputs
        return (
            relative_peak_error(y[:n_check], truth_x),
            relative_peak_error(gu[:, :n_check], gu_ref),
            relative_peak_error(ga[:n_check], ga_ref),
        )

    fp32_errors = errors(evaluate(fp32, u0, alpha, grad_pad))
    tolerances = tuple(
        max(_FP16X3_TOL_FACTOR * err, floor)
        for err, floor in zip(fp32_errors, (2e-6, 8e-6, 8e-6), strict=True)
    )
    log.debug(
        "FP32 errors (output, features, alpha) %s, tolerances %s",
        fp32_errors,
        tolerances,
    )

    def validate() -> bool:
        outputs = evaluate(fp16x3, u0, alpha, grad_pad)
        if not all(torch.isfinite(value).all() for value in outputs):
            return False
        if not all(
            err < tol for err, tol in zip(errors(outputs), tolerances, strict=True)
        ):
            return False
        del outputs
        for inputs in finite_inputs:
            outputs = evaluate(fp16x3, *inputs)
            if not all(torch.isfinite(value).all() for value in outputs):
                return False
        return True

    key = (cf, lmax)
    family = "stack_fp16x3_parity" if parity else "stack_fp16x3"

    def conclude() -> tuple | None:
        """Validate candidates through the temporary launch table."""
        # === Step 3. Find a pin combination that validates as a whole ===
        pin = None
        for candidate in _FP16X3_PIN_CANDIDATES:
            install((candidate,) * 4)
            if validate():
                pin = candidate
                break
        if pin is None:
            log.debug(
                f"BEST {family}[{key}]: no pin combination validates; "
                "the fp32 stack stays in charge"
            )
            return None
        log.debug(f"[pin combination: {pin}]")

        # === Step 4. Validate one kernel at a time with its peers pinned ===
        chosen: list[GemmConfig] = []
        for slot, ranking in enumerate(ranked):
            for rank, (ms, cfg) in enumerate(ranking):
                entry = [pin] * 4
                entry[slot] = cfg
                install(tuple(entry))
                if validate():
                    log.debug(f"  {names[slot]}: rank #{rank} {cfg} @ {ms:.3f} ms")
                    chosen.append(cfg)
                    break
            else:
                log.debug(f"BEST {family}[{key}]: no valid {names[slot]} candidate")
                return None

        # === Step 5. Validate the combination or recheck the pin ===
        combined = tuple(chosen)
        install(combined)
        if validate():
            return combined
        log.debug("[joint validation failed, checking the pin combination]")
        pinned = (pin,) * 4
        install(pinned)
        return pinned if validate() else None

    def wins_against_fp32() -> bool:
        """Compare mixing-stack forward and backward time with fp32."""
        grad_speed = torch.randn(n_edge, n_focus, row, device=device)
        timers = {}
        for name, (forward, backward) in (("fp32", fp32), ("fp16x3", fp16x3)):
            run = partial(
                forward, u0, alpha, w0_all, w1_all, gw_all, lmax, cf, apply_alpha
            )
            timers[f"{name} forward"] = run
            timers[f"{name} backward"] = partial(
                backward,
                grad_speed,
                *run(),
                alpha,
                w0t,
                w1t,
                gw_all,
                gwt_all,
                lmax,
                cf,
                apply_alpha,
            )
        times = {
            name: statistics.median(benchmark_launch(fn, iters=10) for _ in range(3))
            for name, fn in timers.items()
        }
        fp32_ms = times["fp32 forward"] + times["fp32 backward"]
        fp16_ms = times["fp16x3 forward"] + times["fp16x3 backward"]
        speedup = fp32_ms / fp16_ms
        verdict = "RECORD" if speedup >= _STACK_WIN_SPEEDUP else "keep the fp32 stack"
        log.debug(
            f"[mixing-stack forward and backward: fp16x3 {fp16_ms:.3f} ms vs fp32 "
            f"{fp32_ms:.3f} ms ({speedup:.3f}x) -> {verdict}; "
            f"forward {times['fp16x3 forward']:.3f}/{times['fp32 forward']:.3f} "
            f"ms, backward {times['fp16x3 backward']:.3f}/"
            f"{times['fp32 backward']:.3f} ms]"
        )
        return speedup >= _STACK_WIN_SPEEDUP

    with _TABLES.trial(family, key, device) as install:
        conclusion = conclude()
        if conclusion is not None and not wins_against_fp32():
            conclusion = None
    log.debug(f"BEST {family}[{key}] = {conclusion}")
    return {family: {key: conclusion}}


class SweepShape(NamedTuple):
    """Dimensions and weight layout of one DPA4 convolution."""

    focus_dim: int
    lmax: int
    n_focus: int = 2
    n_head: int = 1
    parity: bool = False
    rank: int = 1
    mixing_layers: int = 3
    focus_compete: bool = True


@dataclass(frozen=True)
class _SweepSpec:
    """Inference families produced together and the shape each one covers."""

    sweep: Callable[..., SweepResult]
    families: tuple[str, ...]
    key_kind: Literal["focus", "wide", "mixer"] = "focus"
    parity: bool | None = None
    min_level: int = 2

    def missing(self, shape: SweepShape) -> tuple[str, ...]:
        """Return applicable families without a decision on this device."""
        width = shape.focus_dim * shape.n_focus
        key: tuple[int, ...]
        if self.key_kind == "mixer":
            key = rotate_mix_bwd_block_key(width, shape.lmax, shape.rank)
        elif self.key_kind == "wide":
            key = (width, shape.lmax)
        else:
            key = (shape.focus_dim, shape.lmax)
        return tuple(
            family
            for family in self.families
            if not (family == "recompute" and shape.focus_dim >= GATE_BMM_MIN_FOCUS_DIM)
            and not has_tile_config(family, key)
        )


_SWEEP_SPECS = {
    # Each pointwise kernel can be timed independently.
    "pointwise": _SweepSpec(sweep_pointwise, ("gate", "recompute", "point")),
    "point_recompute": _SweepSpec(sweep_point_recompute, ("point_recompute",)),
    "rotate_fwd": _SweepSpec(sweep_rotate_fwd, ("rotate_mix_fwd",), "wide"),
    "rotate_bwd": _SweepSpec(sweep_rotate_bwd, ("rotate_mix_bwd_block",), "mixer"),
    # A block win is relative to the per-edge winner from the same sweep.
    "flash_bwd": _SweepSpec(
        sweep_flash_bwd, ("flash_bwd_edge", "flash_bwd_block"), "wide"
    ),
    "fp32": _SweepSpec(sweep_fp32, ("stack_fp32",), parity=False),
    "fp32_parity": _SweepSpec(sweep_fp32, ("stack_fp32_parity",), parity=True),
    "m0_gate": _SweepSpec(sweep_m0_gate, ("stack_m0_gate",)),
    "fp16x3": _SweepSpec(sweep_fp16x3, ("stack_fp16x3",), parity=False, min_level=3),
    "fp16x3_parity": _SweepSpec(
        sweep_fp16x3, ("stack_fp16x3_parity",), parity=True, min_level=3
    ),
}
INFERENCE_GROUPS = tuple(_SWEEP_SPECS)


def _inference_sweep(
    group: str, shape: SweepShape, missing: tuple[str, ...] | None = None
) -> Callable[..., SweepResult]:
    """Bind the shape arguments specific to one inference group."""
    spec = _SWEEP_SPECS[group]
    if group == "pointwise":
        return partial(spec.sweep, families=missing)
    if group == "flash_bwd":
        return partial(spec.sweep, n_head=shape.n_head)
    if group == "rotate_bwd":
        return partial(spec.sweep, rank=shape.rank)
    if spec.parity is not None:
        return partial(
            spec.sweep,
            n_layers=shape.mixing_layers,
            parity=spec.parity,
            apply_alpha=shape.focus_compete and shape.n_focus > 1,
        )
    return spec.sweep


def _run_sweeps(
    shape: SweepShape,
    sweeps: Iterable[tuple[str, Callable[..., SweepResult]]],
    registered: SweepResult,
    *,
    n_edge: int | None,
    device: torch.device | str,
    release_cache: bool,
) -> None:
    """Publish completed groups once, in order, for subsequent measurements."""
    for name, sweep in sweeps:
        log.debug("Measuring %s", name)
        result = sweep(
            shape.focus_dim,
            shape.lmax,
            n_focus=shape.n_focus,
            n_edge=n_edge,
            device=device,
        )
        for family, entries in result.items():
            register_tile_configs(family, entries)
            registered.setdefault(family, {}).update(entries)
        if release_cache:
            # Large synthetic tensors compete with the model during a freeze.
            torch.cuda.empty_cache()


def sweep_shape(
    shape: SweepShape,
    groups: Sequence[str],
    *,
    training: Mapping[str, Callable[..., SweepResult]] | None = None,
    device: torch.device | str = "cuda",
    n_edge: int | None = None,
) -> SweepResult:
    """Remeasure explicit groups in order, including keys with existing decisions."""
    registered: SweepResult = {}
    sweeps = (
        (
            name,
            training[name]
            if training and name in training
            else _inference_sweep(name, shape),
        )
        for name in groups
    )
    with kernel_target(torch.device(device)):
        _run_sweeps(
            shape, sweeps, registered, n_edge=n_edge, device=device, release_cache=False
        )
    return registered


def collect_model_sweep_specs(
    model: torch.nn.Module,
    *,
    active_only: bool = False,
) -> list[SweepShape]:
    """Collect full value-path shape specs including mixer rank and depth.

    Preserve model order and skip duplicate shapes. With ``active_only``,
    include only convolutions bound to a Triton inference value path.
    """
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        SO2Convolution,
    )
    from deepmd.execution.kernels.dpa4.so2 import (
        value_path_supported,
    )

    specs: list[SweepShape] = []
    for conv in model.modules():
        if not isinstance(conv, SO2Convolution):
            continue
        if active_only:
            if conv._triton_value_path is None or conv._cuda_conv_fn is not None:
                continue
        elif not value_path_supported(conv):
            continue
        n_head = conv.n_atten_head if not active_only or conv._flash_atten_fn else 0
        mixer = conv.radial_degree_mixer
        rank = int(mixer.rank) if mixer is not None else 0
        spec = SweepShape(
            conv.so2_focus_dim,
            conv.lmax,
            conv.n_focus,
            n_head,
            bool(conv.parity),
            rank,
            int(conv.mixing_layers),
            bool(conv.focus_compete),
        )
        if spec not in specs:
            specs.append(spec)
    return specs


def _missing_sweeps(
    shape: SweepShape, level: int
) -> list[tuple[str, Callable[..., SweepResult]]]:
    """Select uncovered groups on the active tuning device."""
    pending = []
    for group, spec in _SWEEP_SPECS.items():
        if level < spec.min_level or (group == "flash_bwd" and not shape.n_head):
            continue
        if spec.parity is not None and spec.parity != shape.parity:
            continue
        missing = spec.missing(shape)
        if missing:
            pending.append((group, _inference_sweep(group, shape, missing)))
    return pending


def tune_missing_configs(
    shape_keys: Sequence[SweepShape],
    *,
    level: int,
    device: torch.device | str = "cuda",
    n_edge: int | None = None,
) -> SweepResult:
    """Sweep and register every table key the given shapes need but lack.

    Each entry is a shape returned by :func:`collect_model_sweep_specs`.
    """
    registered: SweepResult = {}
    if level < 2:
        return registered
    # Lookup, Triton launches, timing events and publication share one GPU.
    device = torch.device(device)
    with kernel_target(device):
        for shape in shape_keys:
            pending = _missing_sweeps(shape, level)
            if not pending:
                continue
            log.info(
                "Tuning DPA4 Triton kernels on %s for focus_dim=%d, lmax=%d, "
                "n_focus=%d, rank=%d. Selected groups: %s. "
                "Kernel compilation may take several minutes.",
                torch.cuda.get_device_name(device),
                shape.focus_dim,
                shape.lmax,
                shape.n_focus,
                shape.rank,
                ", ".join(group for group, _ in pending),
            )
            _run_sweeps(
                shape,
                pending,
                registered,
                n_edge=n_edge,
                device=device,
                release_cache=True,
            )
    return registered
