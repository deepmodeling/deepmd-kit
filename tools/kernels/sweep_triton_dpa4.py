# SPDX-License-Identifier: LGPL-3.0-or-later
"""Search Triton launch configurations for DPA4 on an NVIDIA GPU.

Sweep one shape or the missing inference entries of a training checkpoint::

    python tools/kernels/sweep_triton_dpa4.py --cf 32 --lmax 2 --kernels point_train
    python tools/kernels/sweep_triton_dpa4.py --model model.pt --level 3

For an explicit shape, --kernels accepts the inference groups and two training
groups, point_train and gated_second_order. Each training triple denotes
(BLOCK_M, num_warps, num_stages). The checkpoint mode uses the same shape
selection and numerical checks as freeze. Merge the printed device entry
into BUILTIN_TILE_CONFIGS in deepmd.execution.kernels.dpa4.gpu.nv.triton.tile_config_data.
Use a saturated edge count for table generation. A small --edges value
is suitable for checking launches.

The runtime module tile_configs documents the family keys, numerical
requirements and speedup margins. The explicit shape mode measures every
requested group, including existing entries. A value of None records a
measured preference for the default schedule. Keep absent keys distinct
so freeze can tune an uncovered shape.

Regenerate fp16x3 and fp16x3_parity separately after any kernel change.
The Triton pipeliner can produce NaN rows for a particular launch grid.
The sweep checks forward and force backward against an fp64 reference,
checks finiteness across several edge counts including the requested one,
and compares whole-stack time against tuned fp32. Never insert a launch
chosen from standalone timing into an fp16x3 table.
"""

from __future__ import (
    annotations,
)

import logging
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
)

import torch
import triton
from sweep import (
    best_launch,
    print_table,
    setup_device,
    sweep_parser,
)

from deepmd.execution.kernels.dispatch import (
    triton_available,
)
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

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


def _sweep_training(
    family: str,
    cf: int,
    lmax: int,
    launch: Callable[[int, int, int], None],
) -> SweepResult:
    config = best_launch(
        family,
        (_BLOCK_M_CANDIDATES, (2, *_WARP_CANDIDATES), _STAGE_CANDIDATES),
        lambda bm, warps, stages: partial(launch, bm, warps, stages),
        (triton.runtime.errors.OutOfResources,),
    )
    return {family: {(cf, lmax): config}}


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

    return _sweep_training("point_train", cf, lmax, launch)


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

    randn = partial(torch.randn, device=device, dtype=torch.float32)
    hz = randn(n_focus, n_edge, row)
    hq = randn(n_focus, n_edge, gate_width)
    grad = randn(n_focus, n_edge, row)
    z = randn(n_focus, n_edge, row)
    gw = randn(n_focus, cf, gate_width) * 0.05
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

    return _sweep_training("gated_second_order", cf, lmax, launch)


SWEEPS = {
    **_SWEEP_SPECS,
    "gated_second_order": _SweepSpec(
        sweep_gated_second_order, "gated_second_order", "focus"
    ),
    "point_train": _SweepSpec(sweep_point_train, "point_train", "focus"),
}


def main() -> None:
    parser = sweep_parser(
        "Sweep DPA4 Triton kernels for one shape or the missing keys of a checkpoint.",
        tuple(SWEEPS),
        require_shape=False,
    )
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
    args = parser.parse_args()
    if args.model is None and (args.cf is None or args.lmax is None):
        parser.error("either --model or both --cf and --lmax are required")
    device = setup_device(parser, args.device)
    if not triton_available(device):
        parser.error(f"Triton is unavailable on {device}.")
    logging.basicConfig(format="%(message)s")
    logging.getLogger("deepmd.execution.kernels.dpa4.gpu.nv.triton.tuning").setLevel(
        logging.DEBUG
    )

    if args.model is not None:
        from deepmd.execution.bindings.factory import (
            get_model,
        )
        from deepmd.execution.checkpoint import (
            checkpoint_model_params,
            load_model_state,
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
        print(
            f"cf={args.cf} lmax={args.lmax} focus={args.focus} heads={args.heads} "
            f"layers={args.layers} edges={args.edges}"
        )
        registered = {}
        for name in args.kernels:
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
        print_table("tile_config_data.py", registered)
    else:
        print("all requested keys are already covered; nothing swept")


if __name__ == "__main__":
    main()
