# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Sweep the launch-configuration tables of the shape-tuned SeZM kernels.

Sweep one explicit shape or all uncovered shapes of a checkpoint.
The output is a device entry for the built-in Triton launch tables.

Usage
-----
::

    python benchmarks/sweep_triton_dpa4.py \\
        --cf CF --lmax LMAX [--kernels FAMILY[,FAMILY...]] [--focus F]
        [--heads H] [--edges E] [--device cuda:0]

    python benchmarks/sweep_triton_dpa4.py \\
        --model model.pt [--level 3] [--edges E] [--device cuda:0]

``--kernels`` selects the sweep groups (default: all):

``pointwise``
    The gate / recompute / backward-pointwise kernels, keyed
    ``(focus_dim, lmax)`` -> the ``gate`` / ``recompute`` / ``point``
    families.  For ``cf >= GATE_BMM_MIN_FOCUS_DIM`` the gate projection
    runs as a cuBLAS bmm (reported once for reference) and the recompute
    kernel is not swept because it is never launched in that regime.
``point_recompute``
    The fused sigmoid-recompute + backward-pointwise kernel, keyed
    ``(focus_dim, lmax)`` -> ``point_recompute``.  The family is a win list:
    the fused kernel is recorded only when it beats the tuned separate
    projection and pointwise schedule by at least 3%.
``rotate_fwd``
    The rotate+mix forward kernel, keyed ``(C_wide, lmax)`` ->
    ``rotate_mix_fwd``; ``None`` records that the upstream default won.
``rotate_bwd``
    The edge-block rotate+mix backward against the per-edge kernel, keyed
    ``(C_wide, lmax)`` -> ``rotate_mix_bwd_block``.  The family is a win
    list: the entry is a configuration only when the speedup exceeds the
    3% noise margin, otherwise ``None`` keeps the per-edge kernel.
``flash_bwd``
    The edge-block flash-attention backward against the per-edge kernel,
    keyed ``(C_wide, lmax)`` -> ``flash_bwd_block``; the same win-list
    rule applies.
``fp32``
    The IEEE-fp32 mixing-stack GEMMs, keyed ``(focus_dim, lmax)`` ->
    ``stack_fp32``.  The ``m = 0`` forward, ``|m| = 1`` forward and combined
    backward kernels are timed independently because their matrix widths and
    epilogues place different pressure on a launch tile.
``fp32_parity``
    The same three GEMMs for the reflection-preserving (parity) weights,
    whose ``|m| = 1`` blocks are half as wide, keyed ``(focus_dim, lmax)`` ->
    ``stack_fp32_parity``.  Only convolutions with parity weights request it.
``m0_gate``
    The fp32 ``m = 0`` GEMM with its sigmoid projection and residual gate
    epilogue fused, keyed ``(focus_dim, lmax)`` -> ``stack_m0_gate``.  This
    register-heavy schedule is recorded only when it beats the tuned separate
    GEMM + projection + gate path by at least 3%.
``fp16x3``
    The four fp16x3 mixing-stack GEMMs, keyed ``(focus_dim, lmax)`` ->
    ``stack_fp16x3``.  Every candidate is ranked by standalone kernel time,
    validated end to end against an fp64 reference of the whole stack, then
    compared with the tuned fp32 stack over the full forward-plus-force-
    backward path.  ``None`` records that no candidate validated or that
    fp16x3 failed the 1% win margin.
``fp16x3_parity``
    The same sweep for the reflection-preserving (parity) weights, keyed
    ``(focus_dim, lmax)`` -> ``stack_fp16x3_parity``.  Only convolutions with
    parity weights request it, and it runs at ``DP_TRITON_INFER`` level 3.

Interpretation guidance
-----------------------
The winning ``BLOCK_M`` of the pointwise kernels and the winning ``BLOCK_E``
of the edge-block kernels shrink monotonically as the register-pressure
products ``lmax * next_power_of_2(cf)`` and ``lmax * next_power_of_2(C_wide)``
grow; a candidate on the wrong side of the spill point can be an order of
magnitude slower, which is why the tables are exact-keyed rather than
heuristic.  IEEE-fp32 stack configurations are validated against the
fallback because changing the K tile can regroup partial sums.  Winning
configurations are insensitive to the edge count once the device is saturated
(the defaults sweep at 6.5e5 edges); small systems are launch-bound and
insensitive to the choice altogether.

fp16x3 validation is mandatory
------------------------------
Some ``(num_warps, num_stages)`` combinations of the fp16x3 three-``tl.dot``
k-loop are miscompiled by the Triton software pipeliner into silent NaN rows.
The affected set shifts both with any change to the kernel body *and with the
edge count*: a config finite at one count can produce NaN at another, because
the miscompilation follows the launch grid rather than the data.  The fp16x3
sweep therefore validates every candidate through the full operator (forward
and force backward) in two ways before timing may crown it: an fp64 accuracy
check at a fixed count, and a finiteness check across an intermediate spread
of edge counts (``_FP16X3_FINITE_EDGES``) plus the main sweep count.  A
candidate that is inaccurate or non-finite at any of these is skipped.  The
edge-count spread reduces but cannot eliminate the risk (no finite sample
certifies every count), which is why ``num_stages == 1`` -- the
pipeliner-free family that is structurally NaN-free at any count -- stays in
the candidate grid.  Writing a hand-picked configuration into the tables
without this validation risks silently corrupted inference.  Sweeps at
``lmax >= 5`` compile deeply unrolled kernels and can take several minutes per
candidate; the reduced candidate grid keeps this tractable.
"""

from __future__ import (
    annotations,
)

import argparse
import itertools
import logging

import torch
import triton

from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
    _stack_point_bwd_kernel,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.tile_configs import (
    GATE_BMM_MIN_FOCUS_DIM,
    register_tile_configs,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.tuning import (
    _BLOCK_M_CANDIDATES,
    _STAGE_CANDIDATES,
    _SWEEP_SPECS,
    _WARP_CANDIDATES,
    SweepResult,
    _run_sweep,
    _saturating_edges,
    _SweepSpec,
    collect_model_sweep_specs,
    tune_missing_configs,
)
from deepmd.execution.kernels.launch.autotune import (
    benchmark_launch,
)


def sweep_point_train(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the backward pointwise launch under the training profile.

    Training launches the kernel in bf16 with the layer-input recovery and
    the gate-logit store enabled; both raise register pressure and write
    traffic, so the winning tile can sit far from the inference entry. The
    gate sigmoids are recomputed in-kernel below the bmm regime, matching the
    traversal's schedule.

    Parameters
    ----------
    cf : int
        Per-focus channel width ``Cf``.
    lmax : int
        Maximum spherical harmonic degree.
    n_focus : int
        Focus count of the synthetic tensors.
    n_edge : int
        Edge count of the synthetic tensors.
    device : torch.device or str
        CUDA device to sweep on.

    Returns
    -------
    SweepResult
        The ``point_train`` entry under ``(cf, lmax)``.
    """
    device = torch.device(device)
    if n_edge is None:
        n_edge = _saturating_edges(cf)
    row = (3 * lmax + 1) * cf
    gate_width = lmax * cf
    use_bmm = cf >= GATE_BMM_MIN_FOCUS_DIM
    dtype = torch.bfloat16

    grad = torch.randn(n_focus, n_edge, row, device=device, dtype=dtype)
    z_all = torch.randn(1, n_focus, n_edge, row, device=device, dtype=dtype)
    gwt_all = torch.randn(1, n_focus, gate_width, cf, device=device, dtype=dtype) * 0.05
    sig = torch.rand(n_focus, n_edge, gate_width, device=device, dtype=torch.float32)
    u_next = torch.randn(n_focus, n_edge, row, device=device, dtype=dtype)
    gz = torch.empty_like(grad)
    glogit = torch.empty_like(sig)
    u_layer = torch.empty_like(grad)

    def launch(bm: int, warps: int, stages: int) -> None:
        _stack_point_bwd_kernel[(triton.cdiv(n_edge, bm), n_focus)](
            grad,
            z_all,
            sig,
            gwt_all,
            gz,
            glogit,
            u_next,
            u_layer,
            n_edge,
            0,
            L=lmax,
            CF=cf,
            GLOGIT_OUT=use_bmm,
            GLOGIT_STORE=True,
            RECOMPUTE_SIG=not use_bmm,
            RECOVER_INPUT=True,
            BLOCK_M=bm,
            num_warps=warps,
            num_stages=stages,
        )

    best_ms, best_cfg = float("inf"), None
    for bm, w, st in itertools.product(
        _BLOCK_M_CANDIDATES, (2, *_WARP_CANDIDATES), _STAGE_CANDIDATES
    ):
        try:
            ms = benchmark_launch(lambda: launch(bm, w, st))
        except triton.runtime.errors.OutOfResources:
            print(f"  BM={bm:3d} warps={w:2d} stages={st}: out of resources")
            continue
        marker = ""
        if ms < best_ms:
            best_ms, best_cfg = ms, (bm, w, st)
            marker = "  <-"
        print(f"  BM={bm:3d} warps={w:2d} stages={st}: {ms:8.3f} ms{marker}")
    print(f"BEST point_train[({cf}, {lmax})] = {best_cfg}  # {best_ms:.3f} ms")
    return {"point_train": {(cf, lmax): best_cfg}}


def sweep_gated_second_order(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the launch triple of the gated activation's second order.

    The kernel is the nonlinear core of the training path's double backward;
    its winning tile follows the same register-pressure law as the other
    pointwise kernels. Both incoming cotangents are supplied so the sweep
    exercises the full body, and the wide-channel regime is measured with the
    scalar contraction delegated to the caller, matching production.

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
        The ``gated_second_order`` entry under ``(cf, lmax)``.
    """
    from deepmd.execution.kernels.dpa4.gpu.nv.triton.gated_activation import (
        _second_order_kernel,
    )

    device = torch.device(device)
    if n_edge is None:
        n_edge = _saturating_edges(cf)
    row = (3 * lmax + 1) * cf
    gate_width = lmax * cf
    fold_logit = cf >= GATE_BMM_MIN_FOCUS_DIM

    hz = torch.randn(n_focus, n_edge, row, device=device)
    hq = torch.randn(n_focus, n_edge, gate_width, device=device)
    grad = torch.randn(n_focus, n_edge, row, device=device)
    z = torch.randn(n_focus, n_edge, row, device=device)
    gw = torch.randn(n_focus, cf, gate_width, device=device) * 0.05
    gwt = gw.transpose(1, 2).contiguous()
    out_grad = torch.empty_like(grad)
    out_z = torch.empty_like(z)
    out_logit = torch.empty(
        (n_focus, n_edge, gate_width), device=device, dtype=torch.float32
    )

    def launch(bm: int, warps: int, stages: int) -> None:
        _second_order_kernel[(triton.cdiv(n_edge, bm), n_focus)](
            hz,
            hq,
            grad,
            z,
            gw,
            gwt,
            out_grad,
            out_z,
            out_logit,
            grad,
            n_edge,
            L=lmax,
            CF=cf,
            FOLD_LOGIT=fold_logit,
            HAS_HZ=True,
            HAS_HQ=True,
            HAS_ADD=True,
            BLOCK_M=bm,
            num_warps=warps,
            num_stages=stages,
        )

    best_ms, best_cfg = float("inf"), None
    for bm, w, st in itertools.product(
        _BLOCK_M_CANDIDATES, (2, *_WARP_CANDIDATES), _STAGE_CANDIDATES
    ):
        try:
            ms = benchmark_launch(lambda: launch(bm, w, st))
        except triton.runtime.errors.OutOfResources:
            print(f"  BM={bm:3d} warps={w:2d} stages={st}: out of resources")
            continue
        marker = ""
        if ms < best_ms:
            best_ms, best_cfg = ms, (bm, w, st)
            marker = "  <-"
        print(f"  BM={bm:3d} warps={w:2d} stages={st}: {ms:8.3f} ms{marker}")
    print(f"BEST gated_second_order[({cf}, {lmax})] = {best_cfg}  # {best_ms:.3f} ms")
    return {"gated_second_order": {(cf, lmax): best_cfg}}


SWEEPS = {
    **_SWEEP_SPECS,
    "gated_second_order": _SweepSpec(
        sweep_gated_second_order, "gated_second_order", "focus"
    ),
    "point_train": _SweepSpec(sweep_point_train, "point_train", "focus"),
}


def _format_data_fragment(entries: SweepResult) -> str:
    """Render registered entries as a :mod:`.tile_config_data` fragment."""
    if not torch.cuda.is_available():
        return ""
    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    lines = [f'    "{device_name}": {{']
    for family in sorted(entries):
        lines.append(f'        "{family}": {{')
        for key in sorted(entries[family]):
            lines.append(f"            {key}: {entries[family][key]},")
        lines.append("        },")
    lines.append("    },")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep launch configurations of the shape-tuned SeZM "
        "Triton kernels, either for one explicit (cf, lmax) key or for "
        "every key a checkpoint needs."
    )
    parser.add_argument("--cf", type=int, help="per-focus width Cf")
    parser.add_argument("--lmax", type=int, help="maximum degree")
    parser.add_argument("--model", help="checkpoint path; sweeps its missing keys")
    parser.add_argument(
        "--level",
        type=int,
        default=3,
        help="tune for this DP_TRITON_INFER level (with --model)",
    )
    parser.add_argument("--focus", type=int, default=2, help="focus count F")
    parser.add_argument("--heads", type=int, default=1, help="attention head count")
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help=(
            "mixing-stack depth of the fp32 stack sweeps, counting the final "
            "identity layer (with --cf/--lmax; default: the sweep's own 3)"
        ),
    )
    parser.add_argument(
        "--edges",
        type=int,
        default=None,
        help="edge count E (default: width-scaled saturating count)",
    )
    parser.add_argument("--device", default="cuda", help="CUDA device string")
    parser.add_argument(
        "--kernels",
        default=",".join(SWEEPS),
        help=(f"comma list of sweep groups (with --cf/--lmax), from {sorted(SWEEPS)}"),
    )
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")
    logging.getLogger("deepmd.execution.kernels.dpa4.gpu.nv.triton.tuning").setLevel(
        logging.DEBUG
    )

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)

    if args.model is not None:
        from deepmd.checkpoint import (
            checkpoint_model_params,
            load_model_state,
        )
        from deepmd.model import (
            get_model,
        )

        params = checkpoint_model_params(load_model_state(args.model))
        branch_params = (
            list(params["model_dict"].values()) if "model_dict" in params else [params]
        )
        shape_keys = []
        for branch in branch_params:
            for key in collect_model_sweep_specs(get_model(branch)):
                if key not in shape_keys:
                    shape_keys.append(key)
        print(f"model shape specs (cf, lmax, F, H, parity, rank, layers): {shape_keys}")
        registered = tune_missing_configs(
            shape_keys, level=args.level, device=device, n_edge=args.edges
        )
    else:
        if args.cf is None or args.lmax is None:
            parser.error("either --model or both --cf and --lmax are required")
        groups = [name.strip() for name in args.kernels.split(",") if name.strip()]
        unknown = sorted(set(groups) - set(SWEEPS))
        if unknown:
            parser.error(f"unknown sweep groups: {unknown}")
        print(
            f"cf={args.cf} lmax={args.lmax} focus={args.focus} heads={args.heads} "
            f"layers={args.layers} edges={args.edges}"
        )
        registered = {}
        for name in groups:
            print(f"== {name} ==")
            result = _run_sweep(
                SWEEPS[name],
                args.cf,
                args.lmax,
                n_focus=args.focus,
                n_head=args.heads,
                n_edge=args.edges,
                device=device,
                n_layers=args.layers,
            )
            for family, entries in result.items():
                register_tile_configs(family, entries)
                registered.setdefault(family, {}).update(entries)

    if registered:
        print("\n# tile_config_data.py fragment (merge under the GPU name):")
        print(_format_data_fragment(registered))
    else:
        print("all requested keys are already covered; nothing swept")


if __name__ == "__main__":
    main()
