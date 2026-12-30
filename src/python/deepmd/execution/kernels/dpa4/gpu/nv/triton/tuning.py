# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tune uncovered DPA4 Triton launch configurations for a deployment GPU.

Inference and offline table generation share numerical validation and timing.
A measured default is stored as None and is not tuned again on the device.
"""

from __future__ import (
    annotations,
)

import itertools
import logging
import statistics
from contextlib import (
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import triton
from torch.library import (
    wrap_triton,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Sequence,
    )
    from typing import (
        Literal,
    )

from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    SO2Convolution,
    compact_degree_kernel_layout,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.flash_atten import (
    _flash_bwd_block_kernel,
    _flash_bwd_kernel,
    _flash_bwd_op,
    _rotation_strides,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_stack_fp16x3 import (
    _mixing_stack_fp16x3_bwd_op,
    _mixing_stack_fp16x3_op,
    _split_fp16,
    _stack_fp16x3_bwd_kernel,
    _stack_fp16x3_m0_kernel,
    _stack_fp16x3_m1_kernel,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
    _kernel_layout_args,
    _mixing_stack_bwd_op,
    _mixing_stack_op,
    _mixing_stack_reference,
    _rotate_mix_bwd_block_kernel,
    _rotate_mix_bwd_op,
    _rotate_mix_fwd_kernel,
    _stack_gate_kernel,
    _stack_gemm_bwd_kernel,
    _stack_gemm_m0_gate_kernel,
    _stack_gemm_m0_kernel,
    _stack_gemm_m1_kernel,
    _stack_point_bwd_kernel,
    _stack_recompute_kernel,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.tile_configs import (
    _STACK_GEMM_DEFAULT,
    _TABLES,
    GATE_BMM_MIN_FOCUS_DIM,
    ROTATE_MIX_BWD_BLOCK_MAX_RANK,
    gate_config,
    has_tile_config,
    point_config,
    recompute_config,
    register_tile_configs,
    stack_fp32_configs,
)
from deepmd.execution.kernels.dpa4.so2 import (
    value_path_supported,
)
from deepmd.execution.kernels.launch.autotune import (
    benchmark_launch,
)

__all__ = [
    "collect_model_sweep_specs",
    "tune_missing_configs",
]

log = logging.getLogger(__name__)

_BLOCK_M_CANDIDATES = (8, 16, 32, 64)
_WARP_CANDIDATES = (4, 8, 16)
_STAGE_CANDIDATES = (1, 2)

# Edge-block winners never exceed BLOCK_E = 8 on any swept width (the
# per-edge register tile scales with BLOCK_E * C_wide, so larger blocks
# spill first), and every excluded candidate still costs a full Triton
# compilation -- minutes apiece on wide channels at high lmax.
_EDGE_BLOCK_CANDIDATES = tuple(itertools.product((2, 4, 8), (2, 4, 8), (1, 2)))
_ROTATE_FWD_DEFAULT = (2, 2)
_ROTATE_FWD_CANDIDATES = (
    (1, 1),
    (1, 2),
    (2, 1),
    _ROTATE_FWD_DEFAULT,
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

#: Marks a table key that was absent rather than mapped to an entry, so a
#: shadowed lookup can restore the table exactly.
_ABSENT = object()
_NEAR_FASTEST_FACTOR = 1.01
_STACK_WIN_SPEEDUP = 1.01

_DEFAULT_EDGES = 650000


def _saturating_edges(width: int) -> int:
    """Return a device-saturating edge count for the given channel width.

    Winning configurations are insensitive to the edge count once the device
    is saturated (measured winners are stable down to ~2e5 edges and start
    to drift below ~5e4), and the per-edge tensor footprint grows linearly
    with the channel width, so the sweep scales the synthetic edge count
    inversely with the width to keep peak memory roughly constant.  The
    reference point is 6.5e5 edges at width 64 -- the production scale the
    built-in tables were swept at.

    The count is additionally capped so the sweep's peak allocation stays
    within roughly a third of the device's total memory, keeping the freeze
    auto-tuner viable on small-memory GPUs and beside a resident model.
    The per-edge cost model (~160 KB per edge at width 64, scaling with the
    width) is the measured peak of the heaviest group -- the fp16x3 sweep,
    whose ranking buffers, fp64 validation reference and autograd graphs
    dwarf the synthetic tensors themselves.

    The memory budget always wins over tuning quality: measured winners are
    stable down to ~2e5 edges and drift only into neighboring near-optimal
    candidates below that (a few percent of kernel time, never correctness
    -- fp16x3 validity comes from the fp64 check, which is edge-count
    independent), so a reduced count merely costs a sliver of speed.  A
    sweep below 1e5 edges logs a notice to that effect; the hard floor of
    2e4 edges only keeps the timing signal above launch overhead.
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
                "(device total %.1f GB); winning configurations may be a few "
                "percent off the saturated optimum.",
                cap,
                total / 2**30,
            )
        edges = min(edges, cap)
    return edges


# Entries returned by one sweep group: family name -> {shape key: entry}.
SweepResult = dict[str, dict[tuple[int, ...], "tuple | None"]]
GemmConfig = tuple[int, int, int, int, int]


@contextmanager
def _runtime_config_scope(
    family: str, key: tuple[int, int]
) -> Iterator[Callable[[tuple | None], None]]:
    """Yield a config installer that restores prior state on failure."""
    runtime = _TABLES.entries(family)
    had_prior = key in runtime
    prior = runtime.get(key)

    def install(entry: tuple | None) -> None:
        register_tile_configs(family, {key: entry})

    try:
        yield install
    except BaseException:
        if had_prior:
            install(prior)
        else:
            runtime.pop(key, None)
        raise


def _relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return the max relative error of ``a`` against reference ``b``."""
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _block_diag_wigner(n_edge: int, lmax: int, device: torch.device) -> torch.Tensor:
    """Return a random block-diagonal Wigner-D stand-in with shape (E, D, D)."""
    dim = (lmax + 1) ** 2
    wigner = torch.zeros(n_edge, dim, dim, device=device, dtype=torch.float32)
    for degree in range(lmax + 1):
        base, size = degree * degree, 2 * degree + 1
        wigner[:, base : base + size, base : base + size] = torch.randn(
            n_edge, size, size, device=device
        )
    return wigner


# ======================================================================
# Pointwise group (gate / recompute / backward pointwise)
# ======================================================================
def sweep_pointwise(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the gate / recompute / backward-pointwise launch triples.

    Parameters
    ----------
    cf : int
        Per-focus channel width ``Cf``.
    lmax : int
        Maximum spherical harmonic degree.
    n_focus : int
        Focus count of the synthetic tensors; the winners are valid for any
        focus count (the focus stream rides the grid batch axis).
    n_edge : int
        Edge count of the synthetic tensors.
    device : torch.device or str
        CUDA device to sweep on.

    Returns
    -------
    SweepResult
        Entries for ``gate``, ``point`` and (below the bmm regime)
        ``recompute`` under ``(cf, lmax)``.
    """
    device = torch.device(device)
    if n_edge is None:
        n_edge = _saturating_edges(cf)
    row = (3 * lmax + 1) * cf
    gate_width = lmax * cf
    use_bmm = cf >= GATE_BMM_MIN_FOCUS_DIM

    u = torch.randn(n_focus, n_edge, row, device=device)
    z_all = torch.randn(1, n_focus, n_edge, row, device=device)
    gw_all = torch.randn(1, n_focus, cf, gate_width, device=device) * 0.05
    gwt_all = gw_all.transpose(2, 3).contiguous()
    v = torch.empty_like(u)
    sig = torch.rand(n_focus, n_edge, gate_width, device=device, dtype=torch.float32)
    grad = torch.randn(n_focus, n_edge, row, device=device)
    gz = torch.empty_like(grad)
    glogit = torch.empty_like(sig) if use_bmm else sig

    def launch_point(bm: int, warps: int, stages: int) -> None:
        wrap_triton(_stack_point_bwd_kernel)[(triton.cdiv(n_edge, bm), n_focus)](
            grad,
            z_all,
            sig,
            gwt_all,
            gz,
            glogit,
            grad,
            grad,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            GLOGIT_OUT=use_bmm,
            GLOGIT_STORE=use_bmm,
            RECOVER_INPUT=False,
            RECOMPUTE_SIG=False,
            BLOCK_M=bm,
            num_warps=warps,
            num_stages=stages,
        )

    kernels = {
        "gate": lambda bm, w, s: _stack_gate_kernel[(triton.cdiv(n_edge, bm), n_focus)](
            u,
            z_all,
            gw_all,
            v,
            sig,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            SIG_IN=use_bmm,
            BLOCK_M=bm,
            num_warps=w,
            num_stages=s,
        ),
        "recompute": lambda bm, w, s: _stack_recompute_kernel[
            (triton.cdiv(n_edge, bm), n_focus)
        ](
            z_all,
            gw_all,
            sig,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            BLOCK_M=bm,
            num_warps=w,
            num_stages=s,
        ),
        "point": launch_point,
    }
    if use_bmm:
        projection_ms = benchmark_launch(
            lambda: torch.sigmoid(torch.bmm(z_all[0, :, :, :cf], gw_all[0]), out=sig)
        )
        log.debug(f"[bmm sigmoid projection: {projection_ms:.3f} ms]")
        kernels.pop("recompute")

    result: SweepResult = {}
    for family, launch in kernels.items():
        best_ms, best_cfg = float("inf"), None
        for bm, w, s in itertools.product(
            _BLOCK_M_CANDIDATES, _WARP_CANDIDATES, _STAGE_CANDIDATES
        ):
            try:
                ms = benchmark_launch(lambda: launch(bm, w, s))
            except triton.runtime.errors.OutOfResources:
                log.debug(f"  BM={bm:3d} warps={w:2d} stages={s}: out of resources")
                continue
            marker = ""
            if ms < best_ms:
                best_ms, best_cfg = ms, (bm, w, s)
                marker = "  <-"
            log.debug(f"  BM={bm:3d} warps={w:2d} stages={s}: {ms:8.3f} ms{marker}")
        log.debug(f"BEST {family}[({cf}, {lmax})] = {best_cfg}  # {best_ms:.3f} ms")
        result[family] = {(cf, lmax): best_cfg}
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
    device = torch.device(device)
    if n_edge is None:
        n_edge = _saturating_edges(cf)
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

    def launch_point(config: tuple[int, int, int], *, fused: bool) -> None:
        bm, warps, stages = config
        wrap_triton(_stack_point_bwd_kernel)[(triton.cdiv(n_edge, bm), n_focus)](
            grad,
            z_all,
            sig,
            gwt_all,
            gz,
            glogit,
            grad,
            grad,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            GLOGIT_OUT=use_bmm,
            GLOGIT_STORE=use_bmm,
            RECOVER_INPUT=False,
            RECOMPUTE_SIG=fused,
            BLOCK_M=bm,
            num_warps=warps,
            num_stages=stages,
        )

    point = point_config(cf, lmax)
    if use_bmm:

        def project_sigmoid() -> None:
            torch.sigmoid(torch.bmm(z_all[0, :, :, :cf], gw_all[0]), out=sig)
    else:
        recompute = recompute_config(cf, lmax)

        def project_sigmoid() -> None:
            bm, warps, stages = recompute
            wrap_triton(_stack_recompute_kernel)[(triton.cdiv(n_edge, bm), n_focus)](
                z_all,
                gw_all,
                sig,
                n_edge,
                0,
                L=lmax,
                CF=cf,
                BLOCK_M=bm,
                num_warps=warps,
                num_stages=stages,
            )

    def launch_separate() -> None:
        project_sigmoid()
        launch_point(point, fused=False)

    launch_separate()
    torch.cuda.synchronize()
    gz_reference = gz.clone()
    glogit_reference = glogit.clone() if use_bmm else None
    separate_ms = statistics.median(benchmark_launch(launch_separate) for _ in range(3))

    ranked: list[tuple[float, tuple[int, int, int]]] = []
    for config in itertools.product(
        _BLOCK_M_CANDIDATES, _WARP_CANDIDATES, _STAGE_CANDIDATES
    ):
        bm, warps, stages = config
        try:
            launch_point(config, fused=True)
            torch.cuda.synchronize()
            errors = [_relerr(gz, gz_reference)]
            if glogit_reference is not None:
                errors.append(_relerr(glogit, glogit_reference))
            if not bool(torch.isfinite(gz).all()) or max(errors) > 5e-6:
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
    ``(n_focus * cf, lmax)``; ``None`` records that the upstream default
    ``(2, 2)`` is the measured optimum.
    """
    device = torch.device(device)
    c_wide = n_focus * cf
    if n_edge is None:
        n_edge = _saturating_edges(c_wide)
    row = (3 * lmax + 1) * cf
    n_nodes = max(n_edge // 128, 1)

    x = torch.randn(n_nodes, (lmax + 1) ** 2, c_wide, device=device)
    src = torch.randint(0, n_nodes, (n_edge,), device=device)
    wigner = _block_diag_wigner(n_edge, lmax, device)
    layout = compact_degree_kernel_layout(lmax, 1, 1)
    kc = torch.randn(n_edge, layout.projection_width, device=device)
    cb = torch.randn(layout.basis_count, c_wide, device=device)
    u = torch.empty(n_focus, n_edge, row, device=device, dtype=torch.float32)

    kcw, nbas, fold, kcol, knb, kbas = _kernel_layout_args(cb, lmax, 1, c_wide)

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
            KCW=kcw,
            NBAS=nbas,
            FOLD=fold,
            KCOL=kcol,
            KNB=knb,
            KBAS=kbas,
            PACKED=False,
            num_warps=warps,
            num_stages=stages,
        )

    best_ms, best_cfg = float("inf"), None
    for warps, stages in _ROTATE_FWD_CANDIDATES:
        try:
            ms = benchmark_launch(lambda: launch(warps, stages))
        except triton.runtime.errors.OutOfResources:
            continue
        marker = ""
        if ms < best_ms:
            best_ms, best_cfg = ms, (warps, stages)
            marker = "  <-"
        log.debug(f"  warps={warps:2d} stages={stages}: {ms:8.3f} ms{marker}")
    entry = None if best_cfg == _ROTATE_FWD_DEFAULT else best_cfg
    log.debug(
        f"BEST rotate_mix_fwd[({c_wide}, {lmax})] = {entry}  # {best_ms:.3f} ms"
        + ("  (upstream default)" if entry is None else "")
    )
    return {"rotate_mix_fwd": {(c_wide, lmax): entry}}


# ======================================================================
# Edge-block backward groups (win lists against the per-edge kernels)
# ======================================================================
def _win_list_entry(
    family: str, key: tuple[int, int], best: tuple[float, tuple] | None, base_ms: float
) -> tuple | None:
    """Apply the win rule: record the entry only above the 3% margin."""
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
    device = torch.device(device)
    c_wide = n_focus * cf
    if n_edge is None:
        n_edge = _saturating_edges(c_wide)
    dim = (lmax + 1) ** 2
    row = (3 * lmax + 1) * cf
    n_nodes = max(n_edge // 128, 1)

    grad_u = torch.randn(n_focus, n_edge, row, device=device)
    x = torch.randn(n_nodes, dim, c_wide, device=device)
    src = torch.randint(0, n_nodes, (n_edge,), device=device)
    wigner = _block_diag_wigner(n_edge, lmax, device)
    if rank == 0:
        kc = torch.randn(n_edge, lmax + 1, c_wide, device=device)
        cb = torch.randn(1, c_wide, device=device)
    else:
        layout = compact_degree_kernel_layout(lmax, 1, rank)
        kc = torch.randn(n_edge, layout.projection_width, device=device)
        cb = torch.randn(layout.basis_count, c_wide, device=device)

    # The per-edge launch is reached through the same routing rule as
    # production, so a win-list entry that already covers this key would make
    # the baseline the edge-block kernel measured against itself. The baseline
    # therefore runs with both keys of the family pinned to "per-edge", which
    # is exactly the routing the sweep is judging.
    runtime = _TABLES.entries("rotate_mix_bwd_block")
    keys = ((c_wide, lmax), (c_wide, lmax, rank))
    saved = {key: runtime.get(key, _ABSENT) for key in keys}
    runtime.update(dict.fromkeys(keys, None))
    try:
        reference = _rotate_mix_bwd_op(
            grad_u, x, src, wigner, kc, cb, lmax, n_focus, rank
        )
        base_ms = benchmark_launch(
            lambda: _rotate_mix_bwd_op(
                grad_u, x, src, wigner, kc, cb, lmax, n_focus, rank
            ),
            iters=8,
        )
    finally:
        for key, value in saved.items():
            if value is _ABSENT:
                runtime.pop(key, None)
            else:
                runtime[key] = value

    kcw, nbas, fold, kcol, knb, kbas = _kernel_layout_args(cb, lmax, rank, c_wide)

    def launch(block_e: int, warps: int, stages: int) -> tuple[torch.Tensor, ...]:
        gxe = torch.empty(n_edge, dim, c_wide, device=device, dtype=torch.float32)
        gw = torch.zeros_like(wigner)
        gkc = torch.empty_like(kc)
        wrap_triton(_rotate_mix_bwd_block_kernel)[(triton.cdiv(n_edge, block_e),)](
            grad_u,
            x,
            src,
            wigner,
            kc,
            cb,
            gxe,
            gw,
            gkc,
            n_edge,
            x.stride(0),
            x.stride(1),
            *wigner.stride(),
            *gw.stride(),
            L=lmax,
            CF=cf,
            CW=c_wide,
            CP=triton.next_power_of_2(c_wide),
            RANK=rank,
            KCW=kcw,
            NBAS=nbas,
            FOLD=fold,
            KCOL=kcol,
            KNB=knb,
            KBAS=kbas,
            BLOCK_E=block_e,
            PACKED=False,
            num_warps=warps,
            num_stages=stages,
        )
        return gxe, gw, gkc

    best = None
    for cfg in candidates:
        try:
            outputs = launch(*cfg)
            torch.cuda.synchronize()
            err = max(_relerr(o, r) for o, r in zip(outputs, reference))
            if err > 5e-6:
                continue
            ms = benchmark_launch(lambda: launch(*cfg), iters=8)
        except triton.runtime.errors.OutOfResources:
            continue
        if best is None or ms < best[0]:
            best = (ms, cfg)
            log.debug(
                f"  BE={cfg[0]:3d} warps={cfg[1]} stages={cfg[2]}: {ms:8.3f} ms  <-"
            )
    # A rank beyond the shape key's coverage carries its own key, matching the
    # routing rule of ``rotate_mix_bwd_block_config``.
    key = (
        (c_wide, lmax)
        if rank <= ROTATE_MIX_BWD_BLOCK_MAX_RANK
        else (c_wide, lmax, rank)
    )
    return {
        "rotate_mix_bwd_block": {
            key: _win_list_entry("rotate_mix_bwd_block", key, best, base_ms)
        }
    }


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
    device = torch.device(device)
    c_wide = n_focus * cf
    if n_edge is None:
        n_edge = _saturating_edges(c_wide)
    dim = (lmax + 1) ** 2
    reduced_dim = 3 * lmax + 1
    n_nodes = max(n_edge // 128, 1)

    grad_pre_gate = torch.randn(n_nodes, dim, c_wide, device=device)
    x_local = torch.randn(n_edge, n_focus, reduced_dim, cf, device=device)
    wigner_dt = _block_diag_wigner(n_edge, lmax, device)
    # The backward kernels take the rotation layout (``PACKED``) and the
    # Wigner strides explicitly, exactly as ``_launch_backward`` passes them;
    # the sweep always builds a dense ``(E, D, D)`` Wigner, so ``packed`` is
    # False here and the strides are the plain contiguous ones.
    packed, dt_se, dt_sr, dt_sk = _rotation_strides(wigner_dt)
    rescale = torch.rand(dim, device=device, dtype=torch.float32) + 0.5
    alpha = torch.rand(n_edge, n_focus, n_head, device=device, dtype=torch.float32)
    dst = torch.randint(0, n_nodes, (n_edge,), device=device)
    # The backward reads destinations through ``dst``; the CSR view is carried
    # only for the operator's own second-order formula.
    order = torch.argsort(dst)
    row_ptr = torch.cat(
        [
            torch.zeros(1, device=device, dtype=torch.long),
            torch.bincount(dst, minlength=n_nodes).cumsum(0),
        ]
    )

    reference = _flash_bwd_op(
        grad_pre_gate,
        x_local,
        wigner_dt,
        rescale,
        alpha,
        order,
        row_ptr,
        dst,
        lmax,
        n_head,
    )

    def launch_edge(warps: int, stages: int) -> tuple[torch.Tensor, ...]:
        gxl = torch.empty_like(x_local)
        gdt = torch.zeros_like(wigner_dt)
        gw = torch.empty_like(alpha)
        _, gdt_se, gdt_sr, gdt_sk = _rotation_strides(gdt)
        wrap_triton(_flash_bwd_kernel.fn)[(n_edge,)](
            grad_pre_gate,
            x_local,
            wigner_dt,
            rescale,
            alpha,
            dst,
            gxl,
            gdt,
            gw,
            n_edge,
            c_wide,
            grad_pre_gate.stride(0),
            grad_pre_gate.stride(1),
            grad_pre_gate.stride(2),
            x_local.stride(0),
            x_local.stride(1),
            x_local.stride(2),
            x_local.stride(3),
            dt_se,
            dt_sr,
            dt_sk,
            alpha.stride(0),
            alpha.stride(1),
            alpha.stride(2),
            gxl.stride(0),
            gxl.stride(1),
            gxl.stride(2),
            gxl.stride(3),
            gdt_se,
            gdt_sr,
            gdt_sk,
            gw.stride(0),
            gw.stride(1),
            gw.stride(2),
            LMAX=lmax,
            CF=cf,
            HEAD_DIM=cf // n_head,
            NFOCUS=n_focus,
            NHEAD=n_head,
            BLOCK_C=triton.next_power_of_2(c_wide),
            PACKED=packed,
            num_warps=warps,
            num_stages=stages,
        )
        return gxl, gdt, gw

    edge_ranked: list[tuple[float, tuple[int, int]]] = []
    for edge_cfg in itertools.product((1, 2, 4), (1, 2)):
        outputs = launch_edge(*edge_cfg)
        torch.cuda.synchronize()
        err = max(_relerr(output, ref) for output, ref in zip(outputs, reference))
        if err > 5e-6:
            continue
        elapsed = statistics.median(
            benchmark_launch(lambda edge_cfg=edge_cfg: launch_edge(*edge_cfg), iters=8)
            for _ in range(3)
        )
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

    def launch(block_e: int, warps: int, stages: int) -> tuple[torch.Tensor, ...]:
        gxl = torch.empty_like(x_local)
        gdt = torch.zeros_like(wigner_dt)
        gw = torch.empty_like(alpha)
        _, gdt_se, gdt_sr, gdt_sk = _rotation_strides(gdt)
        wrap_triton(_flash_bwd_block_kernel)[(triton.cdiv(n_edge, block_e),)](
            grad_pre_gate,
            x_local,
            wigner_dt,
            rescale,
            alpha,
            dst,
            gxl,
            gdt,
            gw,
            n_edge,
            grad_pre_gate.stride(0),
            grad_pre_gate.stride(1),
            x_local.stride(0),
            x_local.stride(1),
            x_local.stride(2),
            x_local.stride(3),
            dt_se,
            dt_sr,
            dt_sk,
            gxl.stride(0),
            gxl.stride(1),
            gxl.stride(2),
            gxl.stride(3),
            gdt_se,
            gdt_sr,
            gdt_sk,
            L=lmax,
            CF=cf,
            CW=c_wide,
            CP=triton.next_power_of_2(c_wide),
            HEAD_DIM=cf // n_head,
            NHEAD=n_head,
            BLOCK_E=block_e,
            num_warps=warps,
            num_stages=stages,
        )
        return gxl, gdt, gw

    best = None
    for cfg in _EDGE_BLOCK_CANDIDATES:
        try:
            outputs = launch(*cfg)
            torch.cuda.synchronize()
            err = max(_relerr(o, r) for o, r in zip(outputs, reference))
            if err > 5e-6:
                continue
            ms = benchmark_launch(lambda: launch(*cfg), iters=8)
        except triton.runtime.errors.OutOfResources:
            continue
        if best is None or ms < best[0]:
            best = (ms, cfg)
            log.debug(
                f"  BE={cfg[0]:3d} warps={cfg[1]} stages={cfg[2]}: {ms:8.3f} ms  <-"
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
) -> SweepResult:
    """Sweep the three IEEE-fp32 mixing-stack GEMM configurations.

    With ``parity`` the sweep covers the reflection-preserving weights, whose
    ``|m| = 1`` blocks are half as wide, and registers the result under
    ``stack_fp32_parity``.

    The benchmark reproduces the production launch mix of an
    ``n_layers``-layer stack for each slot: ``n_layers - 1`` gated-layer
    launches plus one identity-layer launch in forward, and one final plus
    ``n_layers - 1`` gated-layer launches in backward.  The gated and the
    identity launches differ in their epilogues, so the layer count sets the
    weight of each variant in the timed mix.  The selected tuple is checked
    end to end against the conservative fallback before it is registered.
    """
    device = torch.device(device)
    if n_layers < 2:
        raise ValueError(
            f"the fused mixing stack needs at least 2 layers, got n_layers={n_layers}"
        )
    if n_edge is None:
        n_edge = _saturating_edges(cf)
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
        bm, bn, bk, warps, stages = config
        grid = (triton.cdiv(n_edge, bm) * triton.cdiv(m0, bn), n_focus)
        for layer in range(n_gated):
            wrap_triton(_stack_gemm_m0_kernel)[grid](
                u0,
                w0_all,
                alpha,
                z_all,
                n_edge,
                layer,
                L=lmax,
                CF=cf,
                EPILOGUE=0,
                V_EDGE_MAJOR=False,
                APPLY_ALPHA=False,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=warps,
                num_stages=stages,
            )
        wrap_triton(_stack_gemm_m0_kernel)[grid](
            u0,
            w0_all,
            alpha,
            edge_out,
            n_edge,
            n_gated,
            L=lmax,
            CF=cf,
            EPILOGUE=1,
            V_EDGE_MAJOR=True,
            APPLY_ALPHA=True,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )

    def launch_m1(config: GemmConfig) -> None:
        bm, bn, bk, warps, stages = config
        tiles = (2 if parity else 1) * triton.cdiv(m1, bn)
        grid = (triton.cdiv(n_edge, bm) * tiles, n_focus)
        for layer in range(n_gated):
            wrap_triton(_stack_gemm_m1_kernel)[grid](
                u0,
                w1_all,
                sig,
                alpha,
                focus_out,
                z_all,
                n_edge,
                layer,
                L=lmax,
                CF=cf,
                PARITY=parity,
                HAS_GATE=True,
                V_EDGE_MAJOR=False,
                APPLY_ALPHA=False,
                SAVE_Z=True,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=warps,
                num_stages=stages,
            )
        wrap_triton(_stack_gemm_m1_kernel)[grid](
            u0,
            w1_all,
            sig,
            alpha,
            edge_out,
            z_all,
            n_edge,
            n_gated,
            L=lmax,
            CF=cf,
            PARITY=parity,
            HAS_GATE=False,
            V_EDGE_MAJOR=True,
            APPLY_ALPHA=True,
            SAVE_Z=False,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )

    def launch_bwd(config: GemmConfig) -> None:
        bm, bn, bk, warps, stages = config
        n_tiles = triton.cdiv(m0, bn) + (2 if parity else 1) * triton.cdiv(m1, bn)
        grid = (triton.cdiv(n_edge, bm) * n_tiles, n_focus)
        wrap_triton(_stack_gemm_bwd_kernel)[grid](
            grad_edge,
            grad_edge,
            w0t_all,
            w1t_all,
            alpha,
            grad_u,
            n_edge,
            n_gated,
            L=lmax,
            CF=cf,
            G_EDGE_MAJOR=True,
            FOLD_ALPHA=True,
            RES_IS_GZ=True,
            PARITY=parity,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )
        for layer in range(n_gated - 1, -1, -1):
            wrap_triton(_stack_gemm_bwd_kernel)[grid](
                grad_focus,
                residual,
                w0t_all,
                w1t_all,
                alpha,
                grad_u,
                n_edge,
                layer,
                L=lmax,
                CF=cf,
                G_EDGE_MAJOR=False,
                FOLD_ALPHA=False,
                RES_IS_GZ=False,
                PARITY=parity,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=warps,
                num_stages=stages,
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
    with _runtime_config_scope(family, key) as install:
        n_check = min(n_edge, 4096)
        u_check = u0[:, :n_check].contiguous()
        alpha_check = alpha[:n_check].contiguous()
        grad_check = grad_edge[:n_check].contiguous()
        fallback = (_STACK_GEMM_DEFAULT,) * 3
        install(fallback)
        x_ref, z_ref, u_ref = _mixing_stack_op(
            u_check, alpha_check, w0_all, w1_all, gw_all, lmax, cf, True
        )
        gu_ref, ga_ref, *_ = _mixing_stack_bwd_op(
            grad_check,
            x_ref,
            z_ref,
            u_ref,
            alpha_check,
            w0t_all,
            w1t_all,
            gw_all,
            gwt_all,
            lmax,
            cf,
            True,
        )
        install(configs)
        x_run, z_run, u_run = _mixing_stack_op(
            u_check, alpha_check, w0_all, w1_all, gw_all, lmax, cf, True
        )
        gu_run, ga_run, *_ = _mixing_stack_bwd_op(
            grad_check,
            x_run,
            z_run,
            u_run,
            alpha_check,
            w0t_all,
            w1t_all,
            gw_all,
            gwt_all,
            lmax,
            cf,
            True,
        )
        tensors = (x_run, z_run, gu_run, ga_run)
        errors = tuple(
            _relerr(actual, expected)
            for actual, expected in zip(tensors, (x_ref, z_ref, gu_ref, ga_ref))
        )
        if not all(bool(torch.isfinite(tensor).all()) for tensor in tensors):
            raise RuntimeError(f"non-finite IEEE-fp32 stack result for key {key}")
        if max(errors) > 5e-6:
            raise RuntimeError(
                f"IEEE-fp32 stack config validation failed for key {key}: "
                f"relative errors {errors}"
            )
        log.debug(f"BEST {family}[{key}] = {configs}  # errors {errors}")
        install(configs)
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
    device = torch.device(device)
    if n_edge is None:
        n_edge = _saturating_edges(cf)
    row = (3 * lmax + 1) * cf
    m0 = (lmax + 1) * cf
    gate_width = lmax * cf
    use_bmm = cf >= GATE_BMM_MIN_FOCUS_DIM

    u = torch.randn(n_focus, n_edge, row, device=device)
    w0 = torch.randn(1, n_focus, m0, m0, device=device) * 0.2
    gw = torch.randn(1, n_focus, cf, gate_width, device=device) * 0.05
    z = torch.empty(1, n_focus, n_edge, row, device=device, dtype=torch.float32)
    v = torch.empty_like(u)
    sig = torch.empty(n_focus, n_edge, gate_width, device=device, dtype=torch.float32)
    m0_cfg = stack_fp32_configs(cf, lmax)[0]
    gate_cfg = gate_config(cf, lmax)

    def launch_separate() -> None:
        bm, bn, bk, warps, stages = m0_cfg
        wrap_triton(_stack_gemm_m0_kernel)[
            (triton.cdiv(n_edge, bm) * triton.cdiv(m0, bn), n_focus)
        ](
            u,
            w0,
            u,
            z,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            EPILOGUE=0,
            V_EDGE_MAJOR=False,
            APPLY_ALPHA=False,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )
        if use_bmm:
            torch.sigmoid(torch.bmm(z[0, :, :, :cf], gw[0]), out=sig)
        bm, warps, stages = gate_cfg
        wrap_triton(_stack_gate_kernel)[(triton.cdiv(n_edge, bm), n_focus)](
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

    launch_separate()
    torch.cuda.synchronize()
    references = (z[0, :, :, :m0].clone(), v[:, :, :m0].clone(), sig.clone())
    separate_ms = statistics.median(benchmark_launch(launch_separate) for _ in range(3))

    block_k = 32 if m0 % 32 == 0 else 16
    ranked: list[tuple[float, tuple[int, int, int, int]]] = []
    for bm, warps in itertools.product(_BLOCK_M_CANDIDATES, (4, 8)):
        config = (bm, block_k, warps, 1)

        def launch() -> None:
            bm, bk, warps, stages = config
            wrap_triton(_stack_gemm_m0_gate_kernel)[(triton.cdiv(n_edge, bm), n_focus)](
                u,
                w0,
                gw,
                v,
                z,
                sig,
                n_edge,
                0,
                L=lmax,
                CF=cf,
                BLOCK_M=bm,
                BLOCK_K=bk,
                num_warps=warps,
                num_stages=stages,
            )

        try:
            launch()
            torch.cuda.synchronize()
            outputs = (z[0, :, :, :m0], v[:, :, :m0], sig)
            error = max(
                _relerr(output, ref) for output, ref in zip(outputs, references)
            )
            if not all(bool(torch.isfinite(output).all()) for output in outputs):
                continue
            if error > 5e-6:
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
def sweep_fp16x3(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
    parity: bool = False,
) -> SweepResult:
    """Sweep and validate the four fp16x3 stack GEMM configurations.

    With ``parity`` the sweep covers the reflection-preserving weights, whose
    ``|m| = 1`` blocks are half as wide and launch over two sign tiles, and
    concludes into the ``stack_fp16x3_parity`` family.

    Returns the ``stack_fp16x3`` entry under the key ``(cf, lmax)``:
    the fastest fp64-validated combination, or ``None`` when no candidate
    validates (the fp32 stack stays in charge).  Validation runs through
    the production operator, so trial configurations are registered into
    the runtime table during the sweep; the final conclusion is registered
    unconditionally on exit.
    """
    device = torch.device(device)
    if n_edge is None:
        n_edge = _saturating_edges(cf)
    n_layers = 3
    m0 = (lmax + 1) * cf
    m1 = (1 if parity else 2) * lmax * cf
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
    w0h, w0l = _split_fp16(w0_all)
    w1h, w1l = _split_fp16(w1_all)
    w0t = w0_all.transpose(2, 3).contiguous()
    w1t = w1_all.transpose(2, 3).contiguous()
    gwt_all = gw_all.transpose(2, 3).contiguous()
    w0th, w0tl = _split_fp16(w0t)
    w1th, w1tl = _split_fp16(w1t)
    z_all = torch.empty(
        n_layers - 1, n_focus, n_edge, row, device=device, dtype=torch.float32
    )
    out = torch.empty_like(u0)
    sig = torch.full((n_focus, n_edge, half), 0.5, device=device, dtype=torch.float32)
    gz = torch.randn(n_focus, n_edge, row, device=device)
    g_res = torch.randn(n_focus, n_edge, row, device=device)
    gu = torch.empty_like(u0)

    def launch_m0(bm: int, bn: int, bk: int, warps: int, stages: int) -> None:
        wrap_triton(_stack_fp16x3_m0_kernel)[
            (triton.cdiv(n_edge, bm) * triton.cdiv(m0, bn), n_focus)
        ](
            u0,
            w0h,
            w0l,
            alpha,
            z_all,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            EPILOGUE=0,
            V_EDGE_MAJOR=False,
            APPLY_ALPHA=False,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )

    def launch_m1(bm: int, bn: int, bk: int, warps: int, stages: int) -> None:
        wrap_triton(_stack_fp16x3_m1_kernel)[
            (
                triton.cdiv(n_edge, bm) * ((2 if parity else 1) * triton.cdiv(m1, bn)),
                n_focus,
            )
        ](
            u0,
            w1h,
            w1l,
            sig,
            alpha,
            out,
            z_all,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            HAS_GATE=True,
            V_EDGE_MAJOR=False,
            APPLY_ALPHA=False,
            SAVE_Z=True,
            PARITY=parity,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )

    def launch_bwd(
        is_m1: bool, bm: int, bn: int, bk: int, warps: int, stages: int
    ) -> None:
        width = m1 if is_m1 else m0
        tiles = (2 if parity and is_m1 else 1) * triton.cdiv(width, bn)
        wh, wl = (w1th, w1tl) if is_m1 else (w0th, w0tl)
        wrap_triton(_stack_fp16x3_bwd_kernel)[
            (triton.cdiv(n_edge, bm) * tiles, n_focus)
        ](
            gz,
            g_res,
            wh,
            wl,
            alpha,
            gu,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            IS_M1=is_m1,
            G_EDGE_MAJOR=False,
            FOLD_ALPHA=False,
            RES_IS_GZ=False,
            PARITY=parity,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )

    launchers = {
        0: launch_m0,
        1: launch_m1,
        2: lambda *cfg: launch_bwd(False, *cfg),
        3: lambda *cfg: launch_bwd(True, *cfg),
    }
    names = ("forward m0", "forward |m|=1", "backward m0", "backward |m|=1")

    # === Step 1. Rank every candidate per kernel by standalone time ===
    ranked: dict[int, list[tuple[float, tuple]]] = {}
    for slot, launch in launchers.items():
        results = []
        for cfg in _FP16X3_GEMM_CANDIDATES:
            try:
                ms = benchmark_launch(lambda: launch(*cfg), iters=10)
            except triton.runtime.errors.OutOfResources:
                continue
            results.append((ms, cfg))
        results.sort()
        ranked[slot] = results

    # === Step 2. fp64 whole-op reference and validation harness ===
    n_check = min(_FP16X3_CHECK_EDGES, n_edge)
    truth_x, _, _ = _mixing_stack_reference(
        u0[:, :n_check].double(),
        alpha[:n_check].double(),
        w0_all.double(),
        w1_all.double(),
        gw_all.double(),
        lmax,
        cf,
        True,
    )
    truth_x = truth_x.float()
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
    grad_seed = torch.randn(n_check, n_focus, row, device=device)
    gu_ref, _ = torch.autograd.grad(x_ref, [u0_ref, alpha_ref], grad_seed.double())
    gu_ref = gu_ref.float()
    grad_pad = torch.zeros(n_edge, n_focus, row, device=device, dtype=torch.float32)
    grad_pad[:n_check] = grad_seed

    # Pre-built inputs for the cross-edge-count finiteness check (see
    # ``_FP16X3_FINITE_EDGES``).  Weights are edge-count independent, so only
    # the activation and the backward seed are rebuilt per count; counts at or
    # above the main sweep count are covered by ``whole_op_errors`` and skipped.
    finite_edges = [m for m in _FP16X3_FINITE_EDGES if m < n_edge]
    finite_inputs = [
        (
            torch.randn(n_focus, m, row, device=device),
            torch.rand(m, n_focus, device=device, dtype=torch.float32) + 0.1,
            torch.randn(m, n_focus, row, device=device),
        )
        for m in finite_edges
    ]

    def whole_op_errors() -> tuple[float, float, bool]:
        u0_run = u0.clone().requires_grad_(True)
        alpha_run = alpha.clone().requires_grad_(True)
        x_run, z_run = _mixing_stack_fp16x3_op(
            u0_run, alpha_run, w0_all, w1_all, gw_all, lmax, cf, True
        )
        finite = bool(torch.isfinite(x_run).all()) and bool(torch.isfinite(z_run).all())
        gu_run, _ = torch.autograd.grad(x_run, [u0_run, alpha_run], grad_pad)
        finite = finite and bool(torch.isfinite(gu_run).all())
        return (
            _relerr(x_run[:n_check], truth_x),
            _relerr(gu_run[:, :n_check], gu_ref),
            finite,
        )

    def finite_across_edges() -> bool:
        """Forward + backward finiteness of the installed config at the spread."""
        for u0_m, alpha_m, grad_m in finite_inputs:
            u0_r = u0_m.clone().requires_grad_(True)
            alpha_r = alpha_m.clone().requires_grad_(True)
            x_m, z_m = _mixing_stack_fp16x3_op(
                u0_r, alpha_r, w0_all, w1_all, gw_all, lmax, cf, True
            )
            if not (
                bool(torch.isfinite(x_m).all()) and bool(torch.isfinite(z_m).all())
            ):
                return False
            gu_m, _ = torch.autograd.grad(x_m, [u0_r, alpha_r], grad_m)
            if not bool(torch.isfinite(gu_m).all()):
                return False
        return True

    u0_fp32 = u0.clone().requires_grad_(True)
    alpha_fp32 = alpha.clone().requires_grad_(True)
    x_fp32, _, _ = _mixing_stack_op(
        u0_fp32, alpha_fp32, w0_all, w1_all, gw_all, lmax, cf, True
    )
    fp32_fwd_err = _relerr(x_fp32[:n_check], truth_x)
    gu_fp32, _ = torch.autograd.grad(x_fp32, [u0_fp32, alpha_fp32], grad_pad)
    fp32_bwd_err = _relerr(gu_fp32[:, :n_check], gu_ref)
    tol_fwd = max(_FP16X3_TOL_FACTOR * fp32_fwd_err, 2e-6)
    tol_bwd = max(_FP16X3_TOL_FACTOR * fp32_bwd_err, 8e-6)
    log.debug(
        f"[fp32 reference errors: fwd {fp32_fwd_err:.2e}, bwd {fp32_bwd_err:.2e}; "
        f"tolerances fwd {tol_fwd:.2e}, bwd {tol_bwd:.2e}]"
    )

    def validate() -> bool:
        err_fwd, err_bwd, finite = whole_op_errors()
        if not (finite and err_fwd < tol_fwd and err_bwd < tol_bwd):
            return False
        # Accuracy and main-count finiteness hold; require finiteness across
        # the intermediate edge-count spread before accepting the config.
        return finite_across_edges()

    key = (cf, lmax)
    family = "stack_fp16x3_parity" if parity else "stack_fp16x3"

    def conclude() -> tuple | None:
        """Validate candidates through the live table; return the winner."""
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

        # === Step 4. Per kernel, walk the speed ranking to the first
        # candidate that validates with the other three pinned ===
        chosen: list[tuple] = []
        for slot in range(4):
            picked = None
            for rank, (ms, cfg) in enumerate(ranked[slot]):
                entry = [pin] * 4
                entry[slot] = cfg
                install(tuple(entry))
                if validate():
                    picked = (ms, cfg, rank)
                    break
            if picked is None:
                log.debug(
                    f"BEST {family}[{key}]: {names[slot]} has no "
                    "validating candidate; the fp32 stack stays in charge"
                )
                return None
            chosen.append(picked)
            log.debug(
                f"  {names[slot]}: rank #{picked[2]} {picked[1]} @ {picked[0]:.3f} ms"
            )

        # === Step 5. Joint validation; fall back to the pin on failure ===
        install(tuple(cfg for _ms, cfg, _rank in chosen))
        if not validate():
            log.debug("[joint validation failed; falling back to the pin combination]")
            install((pin,) * 4)
            if not validate():
                log.debug(
                    f"BEST {family}[{key}]: pin combination regressed; "
                    "the fp32 stack stays in charge"
                )
                return None
            chosen = [(float("nan"), pin, -1)] * 4
        conclusion = tuple(cfg for _ms, cfg, _rank in chosen)
        log.debug(f"BEST {family}[{key}] = {conclusion}")
        return conclusion

    def wins_against_fp32() -> bool:
        """Return whether validated fp16x3 wins the whole force path."""
        grad_speed = torch.randn(n_edge, n_focus, row, device=device)
        x_fp32_speed, z_fp32_speed, u_fp32_speed = _mixing_stack_op(
            u0, alpha, w0_all, w1_all, gw_all, lmax, cf, True
        )
        x_fp16_speed, z_fp16_speed = _mixing_stack_fp16x3_op(
            u0, alpha, w0_all, w1_all, gw_all, lmax, cf, True
        )

        def fp32_backward() -> tuple[torch.Tensor, torch.Tensor]:
            return _mixing_stack_bwd_op(
                grad_speed,
                x_fp32_speed,
                z_fp32_speed,
                u_fp32_speed,
                alpha,
                w0t,
                w1t,
                gw_all,
                gwt_all,
                lmax,
                cf,
                True,
            )

        def fp16_backward() -> tuple[torch.Tensor, torch.Tensor]:
            return _mixing_stack_fp16x3_bwd_op(
                grad_speed,
                x_fp16_speed,
                z_fp16_speed,
                alpha,
                w0t,
                w1t,
                gw_all,
                gwt_all,
                lmax,
                cf,
                True,
            )

        timers = {
            "fp32 forward": lambda: _mixing_stack_op(
                u0, alpha, w0_all, w1_all, gw_all, lmax, cf, True
            ),
            "fp16x3 forward": lambda: _mixing_stack_fp16x3_op(
                u0, alpha, w0_all, w1_all, gw_all, lmax, cf, True
            ),
            "fp32 backward": fp32_backward,
            "fp16x3 backward": fp16_backward,
        }
        times = {
            name: statistics.median(benchmark_launch(fn, iters=10) for _ in range(3))
            for name, fn in timers.items()
        }
        fp32_ms = times["fp32 forward"] + times["fp32 backward"]
        fp16_ms = times["fp16x3 forward"] + times["fp16x3 backward"]
        speedup = fp32_ms / fp16_ms
        verdict = "RECORD" if speedup >= _STACK_WIN_SPEEDUP else "keep the fp32 stack"
        log.debug(
            f"[stack whole force path: fp16x3 {fp16_ms:.3f} ms vs fp32 "
            f"{fp32_ms:.3f} ms ({speedup:.3f}x) -> {verdict}; "
            f"forward {times['fp16x3 forward']:.3f}/{times['fp32 forward']:.3f} "
            f"ms, backward {times['fp16x3 backward']:.3f}/"
            f"{times['fp32 backward']:.3f} ms]"
        )
        return speedup >= _STACK_WIN_SPEEDUP

    with _runtime_config_scope(family, key) as install:
        conclusion = conclude()
        if conclusion is not None and not wins_against_fp32():
            conclusion = None
        install(conclusion)
    return {family: {key: conclusion}}


@dataclass(frozen=True)
class _SweepSpec:
    """Describe one independently covered launch-configuration sweep.

    ``parity`` restricts the sweep to convolutions with reflection-preserving
    weights (``True``) or with plain weights (``False``) and is passed on to the
    sweep, which has a variant for each weight layout; ``None`` covers both and
    passes nothing.  ``accepts_layers`` marks sweeps whose timed launch mix
    depends on the mixing-stack depth.
    """

    sweep: Callable[..., SweepResult]
    sentinel_family: str
    key_kind: Literal["focus", "wide"]
    min_level: int = 2
    accepts_heads: bool = False
    accepts_layers: bool = False
    accepts_mixer: bool = False
    parity: bool | None = None


_SWEEP_SPECS = {
    "pointwise": _SweepSpec(sweep_pointwise, "gate", "focus"),
    "point_recompute": _SweepSpec(sweep_point_recompute, "point_recompute", "focus"),
    "rotate_fwd": _SweepSpec(sweep_rotate_fwd, "rotate_mix_fwd", "wide"),
    "rotate_bwd": _SweepSpec(
        sweep_rotate_bwd, "rotate_mix_bwd_block", "wide", accepts_mixer=True
    ),
    "flash_bwd": _SweepSpec(
        sweep_flash_bwd, "flash_bwd_edge", "wide", accepts_heads=True
    ),
    "fp32": _SweepSpec(
        sweep_fp32, "stack_fp32", "focus", accepts_layers=True, parity=False
    ),
    "fp32_parity": _SweepSpec(
        sweep_fp32, "stack_fp32_parity", "focus", accepts_layers=True, parity=True
    ),
    "m0_gate": _SweepSpec(sweep_m0_gate, "stack_m0_gate", "focus"),
    "fp16x3": _SweepSpec(
        sweep_fp16x3, "stack_fp16x3", "focus", min_level=3, parity=False
    ),
    "fp16x3_parity": _SweepSpec(
        sweep_fp16x3, "stack_fp16x3_parity", "focus", min_level=3, parity=True
    ),
}


def _run_sweep(
    spec: _SweepSpec,
    cf: int,
    lmax: int,
    *,
    n_focus: int,
    n_head: int,
    n_edge: int | None,
    device: torch.device | str,
    n_layers: int | None = None,
    rank: int = 1,
) -> SweepResult:
    """Run a sweep through its declarative argument contract.

    ``n_layers`` is forwarded only to depth-dependent sweeps; ``None`` keeps
    each sweep's own default depth. Only mixer-dependent sweeps receive
    the channel-basis rank.
    """
    kwargs: dict[str, Any] = {
        "n_focus": n_focus,
        "n_edge": n_edge,
        "device": device,
    }
    if spec.accepts_heads:
        kwargs["n_head"] = n_head
    if spec.accepts_layers and n_layers is not None:
        kwargs["n_layers"] = n_layers
    if spec.accepts_mixer:
        kwargs["rank"] = rank
    if spec.parity is not None:
        kwargs["parity"] = spec.parity
    return spec.sweep(cf, lmax, **kwargs)


# ======================================================================
# Model-driven tuning
# ======================================================================
def collect_model_sweep_specs(
    model: torch.nn.Module,
    *,
    active_only: bool = False,
) -> list[tuple[int, int, int, int, bool, int, int]]:
    """Collect full value-path shape specs including mixer rank and depth.

    Returns deduplicated
    ``(focus_dim, lmax, n_focus, n_head, parity, rank, mixing_layers)``
    tuples for every supported convolution in ``model``. When ``active_only`` is
    true, skip convolutions whose bound inference route does not invoke the
    Triton value path.
    """
    specs: list[tuple[int, int, int, int, bool, int, int]] = []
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
        spec = (
            conv.so2_focus_dim,
            conv.lmax,
            conv.n_focus,
            n_head,
            bool(conv.parity),
            rank,
            int(conv.mixing_layers),
        )
        if spec not in specs:
            specs.append(spec)
    return specs


def tune_missing_configs(
    shape_keys: Sequence[tuple[int, int, int, int, bool, int, int]],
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
    for cf, lmax, n_focus, n_head, parity, rank, n_layers in shape_keys:
        c_wide = n_focus * cf
        pending: list[tuple[str, _SweepSpec]] = []
        for group, spec in _SWEEP_SPECS.items():
            if level < spec.min_level or (spec.accepts_heads and not n_head):
                continue
            if spec.parity is not None and spec.parity != parity:
                continue
            if (
                spec.sentinel_family == "rotate_mix_bwd_block"
                and rank > ROTATE_MIX_BWD_BLOCK_MAX_RANK
            ):
                key: tuple[int, ...] = (c_wide, lmax, rank)
            else:
                key = (cf, lmax) if spec.key_kind == "focus" else (c_wide, lmax)
            if has_tile_config(spec.sentinel_family, key):
                continue
            pending.append((group, spec))
        if not pending:
            continue
        log.info(
            "Tuning SeZM Triton launch configurations for shape "
            "(focus_dim=%d, lmax=%d, n_focus=%d, rank=%d) on %s: groups %s. "
            "This runs once per uncovered shape; expect minutes on narrow "
            "widths and up to tens of minutes on wide channels at high lmax "
            "(kernel compilation dominates).",
            cf,
            lmax,
            n_focus,
            rank,
            torch.cuda.get_device_name(torch.device(device)),
            [group for group, _spec in pending],
        )
        for _group, spec in pending:
            result = _run_sweep(
                spec,
                cf,
                lmax,
                n_focus=n_focus,
                n_head=n_head,
                n_edge=n_edge,
                device=device,
                n_layers=n_layers,
                rank=rank,
            )
            for family, entries in result.items():
                register_tile_configs(family, entries)
                registered.setdefault(family, {}).update(entries)
            # Synthetic sweep tensors approach a third of the device memory;
            # returning them to the driver between groups keeps consecutive
            # sweeps (and the model being frozen) from fragmenting into OOM.
            torch.cuda.empty_cache()
    return registered
