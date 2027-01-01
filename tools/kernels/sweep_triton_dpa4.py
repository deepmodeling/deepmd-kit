# SPDX-License-Identifier: LGPL-3.0-or-later
"""Search Triton launch configurations for DPA4 on an NVIDIA GPU.

Sweep one shape or the missing inference entries of a training checkpoint::

    python tools/kernels/sweep_triton_dpa4.py --cf 32 --lmax 2 --focus 1 --kernels point_train
    python tools/kernels/sweep_triton_dpa4.py --model model.pt --level 3

For an explicit shape, --kernels accepts the inference groups and two training
groups, point_train and gated_second_order. Each training triple denotes
(BLOCK_M, num_warps, num_stages). Checkpoint mode collects supported
shapes from all model branches. Freeze tunes only active Triton paths. Both
use the same numerical checks. Merge the printed shape entries
into BUILTIN_TILE_CONFIGS in deepmd.execution.kernels.dpa4.gpu.nv.triton.tile_config_data.
Use a saturated edge count for table generation. A small --edges value
is suitable for checking launches. To reproduce the H20 training entries,
pass --focus 1. The focus count changes the launch grid but is absent from
the training table keys.

The tile_configs module documents the keys and defaults. The tuning module
defines numerical checks and speedup thresholds. Explicit shape mode measures
every requested group, including existing entries. None keeps the default
path, including when no candidate qualified. An absent key has no recorded
decision.

Regenerate fp16x3 and fp16x3_parity separately after any kernel change.
The Triton pipeliner can produce NaN rows for a particular launch grid.
The sweep compares stack outputs and input gradients with an fp64 reference.
It checks finiteness at the requested edge count and smaller probe sizes,
then compares forward and backward time against fp32. Never insert a launch
chosen from standalone timing into an fp16x3 table.
"""

from __future__ import (
    annotations,
)

import itertools
import logging
from functools import (
    partial,
)

import torch
from sweep import (
    positive,
    print_table,
    setup_device,
    sweep_parser,
)

from deepmd.execution.kernels.dispatch import (
    triton_available,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.tile_configs import (
    _TABLES,
    GATE_BMM_MIN_FOCUS_DIM,
)
from deepmd.execution.kernels.dpa4.gpu.nv.triton.tuning import (
    INFERENCE_GROUPS,
    POINTWISE_AXES,
    SweepResult,
    SweepShape,
    collect_model_sweep_specs,
    saturating_edges,
    sweep_pointwise,
    sweep_shape,
    tune_missing_configs,
)
from deepmd.execution.kernels.launch.autotune import (
    CHECK_EDGES,
    best_launch,
    launch_matches,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)


def sweep_gated_second_order(
    cf: int,
    lmax: int,
    *,
    n_focus: int = 2,
    n_edge: int | None = None,
    device: torch.device | str = "cuda",
) -> SweepResult:
    """Sweep the launch triple of the gated activation's second order.

    The sweep supplies both cotangents for the double backward. Wide channels
    delegate the scalar contraction to the caller. Focus count sets the grid's
    batch dimension. The table key is ``(cf, lmax)``.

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
        The ``gated_second_order`` entry under ``(cf, lmax)``.
    """
    import triton

    from deepmd.execution.kernels.dpa4.gpu.nv.triton.gated_activation import (
        _second_order_kernel,
        gated_activation_second_order,
        gated_activation_second_order_reference,
    )

    device = torch.device(device)
    if n_edge is None:
        n_edge = saturating_edges(n_focus * cf, lmax, device)
    row = (3 * lmax + 1) * cf
    gate_width = lmax * cf
    fold_logit = cf >= GATE_BMM_MIN_FOCUS_DIM

    randn = partial(torch.randn, device=device, dtype=torch.float32)
    hz = randn(n_focus, n_edge, row)
    hq = randn(n_focus, n_edge, gate_width)
    grad = randn(n_focus, n_edge, row)
    residual = randn(n_focus, n_edge, row)
    z = randn(n_focus, n_edge, row)
    gw = randn(n_focus, cf, gate_width) * 0.05
    gwt = gw.transpose(1, 2).contiguous()
    out_grad = torch.empty_like(grad)
    out_z = torch.empty_like(z)
    out_logit = torch.empty(
        (n_focus, n_edge, gate_width), device=device, dtype=torch.float32
    )

    grad_logit = torch.empty_like(out_logit) if not fold_logit else grad.new_empty(0)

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
            grad_logit,
            residual,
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

    cotangents = (
        randn(n_focus, CHECK_EDGES, row),
        randn(n_focus, CHECK_EDGES, gate_width),
        randn(n_focus, CHECK_EDGES, row),
        randn(n_focus, CHECK_EDGES, row),
    )
    add = randn(n_focus, CHECK_EDGES, row)
    dg, dz, dw = gated_activation_second_order_reference(
        *cotangents, gw, lmax, cf, fold_logit
    )
    expected = (dg + add, dz, dw)

    # The standalone gate shares this key, always projects the logit locally
    # and can receive just the pre-activation cotangent. Round the operands
    # before evaluating its reference so both paths see the same inputs.
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float32
    )
    hz_only, g, activation, weight = (
        t.to(dtype) for t in (cotangents[0], *cotangents[2:], gw)
    )
    standalone = (hz_only, None, g, activation, weight, weight.mT.contiguous())
    standalone_expected = gated_activation_second_order_reference(
        hz_only.float(),
        None,
        g.float(),
        activation.float(),
        weight.float(),
        lmax,
        cf,
        False,
    )

    def validate(bm: int, warps: int, stages: int) -> bool:
        install((bm, warps, stages))
        outputs = gated_activation_second_order(
            *cotangents, gw, gwt, lmax, cf, fold_logit, add_to=add
        )
        if not launch_matches(outputs, expected):
            return False
        outputs = gated_activation_second_order(*standalone, lmax, cf, False)
        return launch_matches(outputs, standalone_expected)

    family, key = "gated_second_order", (cf, lmax)
    blocks, warps, stages = POINTWISE_AXES
    with _TABLES.trial(family, key, device) as install:
        config = best_launch(
            family,
            itertools.product(blocks, (2, *warps), stages),
            lambda bm, w, s: partial(launch, bm, w, s),
            validate,
            (triton.runtime.errors.OutOfResources,),
        )
    return {family: {key: config}}


_TRAINING_SWEEPS = {
    "gated_second_order": sweep_gated_second_order,
    "point_train": partial(sweep_pointwise, families=("point_train",)),
}


def _checkpoint_shapes(filename: str) -> list[SweepShape]:
    """Recover shape-defining tables and priors before releasing the CPU weights."""
    from deepmd.config.branches import (
        DEFAULT_TASK_KEY,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.checkpoint import (
        checkpoint_model_params,
        load_model_state,
    )

    state = load_model_state(filename)
    params = checkpoint_model_params(state)
    branches = params.get("model_dict", {DEFAULT_TASK_KEY: params})
    shapes = []
    with kernel_target(torch.device("cpu")):
        for task, branch in branches.items():
            model = get_model(branch, reference_state=state, prefix=f"model.{task}.")
            for shape in collect_model_sweep_specs(model):
                if shape not in shapes:
                    shapes.append(shape)
    return shapes


def main() -> None:
    groups = (*INFERENCE_GROUPS, *_TRAINING_SWEEPS)
    parser = sweep_parser(
        "Use --model for missing checkpoint entries, or --cf and --lmax for an "
        "explicit shape. Both modes accept --device and --edges. Only checkpoint "
        "mode accepts --level. --kernels, --focus, --heads and --layers apply "
        "to explicit shapes.",
        groups,
    )
    parser.add_argument("--model", help="checkpoint path")
    parser.add_argument(
        "--level", type=int, choices=range(4), help="DP_TRITON_INFER level (default 3)"
    )
    parser.add_argument("--focus", type=positive, help="focus count (default 2)")
    parser.add_argument(
        "--heads", type=positive, help="attention head count (default 1)"
    )
    parser.add_argument(
        "--layers",
        type=positive,
        help="mixing-stack depth including the final layer (minimum 2, default 3)",
    )
    args = parser.parse_args()
    if args.model is not None:
        explicit = ("cf", "lmax", "kernels", "focus", "heads", "layers")
        invalid = [f"--{name}" for name in explicit if getattr(args, name) is not None]
        if invalid:
            parser.error(f"--model cannot be combined with {', '.join(invalid)}")
        level = 3 if args.level is None else args.level
        if level < 2:
            print(f"DP_TRITON_INFER={level} disables launch tuning.")
            return
    else:
        if args.level is not None:
            parser.error("--level requires --model")
        if args.cf is None or args.lmax is None:
            parser.error("either --model or both --cf and --lmax are required")
        if args.layers is not None and args.layers < 2:
            parser.error("--layers must be at least 2")
        if args.heads is not None and args.cf % args.heads:
            parser.error("--heads must divide --cf")

    from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
        TRITON_AVAILABLE,
    )

    if not TRITON_AVAILABLE:
        parser.error("The Triton sweep requires the triton package.")
    device = setup_device(parser, args.device)
    if not triton_available(device):
        parser.error(f"Triton is unavailable on {device}.")
    logging.getLogger("deepmd.execution.kernels.dpa4.gpu.nv.triton.tuning").setLevel(
        logging.DEBUG
    )

    if args.model is not None:
        shape_keys = _checkpoint_shapes(args.model)
        if not shape_keys:
            print("No supported DPA4 Triton layouts were found in this checkpoint.")
            return
        print(f"Model shapes: {shape_keys}")
        registered = tune_missing_configs(
            shape_keys, level=level, device=device, n_edge=args.edges
        )
    else:
        shape = SweepShape(
            args.cf,
            args.lmax,
            args.focus or 2,
            args.heads or 1,
            mixing_layers=args.layers or 3,
        )
        print(f"{shape} edges={args.edges}")
        registered = sweep_shape(
            shape,
            args.kernels or groups,
            training=_TRAINING_SWEEPS,
            device=device,
            n_edge=args.edges,
        )

    if registered:
        print_table("tile_config_data.py", registered, _TABLES.builtins)
    else:
        print("All requested launch entries are present.")


if __name__ == "__main__":
    main()
