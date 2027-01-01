# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile selected tensor calculations with their physical derivatives."""

from __future__ import (
    annotations,
)

import io
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import torch
from torch.fx.experimental import _config as symbolic_config
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.execution.kernels.dispatch import (
    torch_operators_only,
)
from deepmd.execution.programs.compat import (
    aoti_graph_layout_guards,
    configure_inductor,
)
from deepmd.structures import (
    AtomicFrames,
)

if TYPE_CHECKING:
    from deepmd.execution.binding import (
        Evaluator,
    )
    from deepmd.quantities import (
        ModelOutputs,
    )


@dataclass(frozen=True, slots=True)
class Program:
    """An executable and the independent input and result used for verification."""

    data: bytes
    frames: AtomicFrames
    reference: ModelOutputs


def sample_frames(
    target: torch.device, cutoff: float, type_count: int, *, periodic: bool
) -> AtomicFrames:
    """Construct asymmetric configurations with independent frame and atom axes."""
    if cutoff <= 0 or type_count < 1:
        raise ValueError(
            "Whole-frame generation requires a positive cutoff and a type map"
        )
    scale = min(cutoff / 2, 1.5)
    positions = torch.tensor(
        [
            [[0.1, 0.3, 0.2], [0.8, 0.5, 0.6], [1.1, 1.3, 0.7], [1.5, 0.4, 0.9]],
            [[0.2, 0.4, 0.1], [0.6, 0.3, 0.5], [1.2, 0.9, 1.1], [1.9, 0.7, 1.3]],
        ],
        dtype=torch.float64,
        device=target,
    )
    types = torch.arange(8, device=target, dtype=torch.int64).reshape(2, 4) % type_count
    cell = None
    if periodic:
        cell = torch.eye(3, device=target, dtype=positions.dtype).repeat(2, 1, 1)
        cell *= 2 * cutoff
        positions[1, 2, 0] = 2 * cutoff / scale - 0.4
    return AtomicFrames(positions * scale, types, pbc=periodic, cell=cell)


def _compile(evaluate: Evaluator, frames: AtomicFrames) -> Program:
    def calculate(
        positions: torch.Tensor, atom_types: torch.Tensor, *cell: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        batch = AtomicFrames(
            positions, atom_types, pbc=bool(cell), cell=cell[0] if cell else None
        )
        outputs = evaluate(batch)
        masks = {
            f"valid:{name}": outputs.valid(name)
            for name in outputs
            if outputs.specs[name].row_axis is not None
        }
        return {**outputs, **masks}

    # Check a different atom count from the trace to catch specialization.
    check = AtomicFrames(
        frames.positions[:, :3].contiguous(),
        frames.atom_types[:, :3].contiguous(),
        pbc=frames.pbc,
        cell=frames.cell,
    )
    reference = evaluate(check)
    nframes = torch.export.Dim("frames", min=1)
    natoms = torch.export.Dim("atoms", min=1)
    args = (frames.positions, frames.atom_types)
    shapes = ({0: nframes, 1: natoms}, {0: nframes, 1: natoms})
    if frames.cell is not None:
        args += (frames.cell,)
        shapes += ({0: nframes},)
    with torch_operators_only(), symbolic_config.patch(backed_size_oblivious=True):
        traced = make_fx(
            calculate, tracing_mode="symbolic", _allow_non_fake_inputs=True
        )(*args)
        exported = torch.export.export(
            traced,
            args,
            dynamic_shapes=shapes,
            strict=False,
            prefer_deferred_runtime_asserts_over_guards=True,
        )
    options = configure_inductor(aoti=True)
    # The uniform frame width is a symbolic fill value. Inductor's cumsum
    # rewrite assumes the fill is a literal when forming the frame offsets.
    options["pattern_matcher"] = False
    buffer = io.BytesIO()
    with torch.no_grad(), aoti_graph_layout_guards():
        torch._inductor.aoti_compile_and_package(
            exported, package_path=buffer, inductor_configs=options
        )
    return Program(buffer.getvalue(), check, reference)


def compile_callable(evaluate: Evaluator) -> Evaluator:
    """Attach a lazy graph compiler to the selected source calculation."""
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )

    if evaluate.plan is None:
        if evaluate.responses.source is not None:
            from deepmd.execution.response.differentiate import (
                frame_response,
            )

            # An already compiled energy would require a double backward
            # for force supervision. Trace its internal pullbacks first.
            program = torch.compile(
                frame_response, fullgraph=True, isolate_recompiles=True
            )
            trace_gradients = torch._dynamo.config.patch(trace_autograd_ops=True)
            return replace(evaluate, frame_program=trace_gradients(program))
        compute = torch.compile(evaluate.computation.compute, fullgraph=True)
        return replace(
            evaluate,
            computation=replace(evaluate.computation, compute=compute),
        )
    return replace(evaluate, executor=ModelExecutor(evaluate.model))


def compile_program(evaluate: Evaluator) -> tuple[Program, ...]:
    """Compile both physical boundaries of a dense, whole-frame calculation."""
    request = evaluate.request
    if request.features or request.parameter_gradients or request.feature_gradients:
        raise ValueError("Features and parameter gradients require a .pt source")
    if evaluate.responses.hessian is not None or evaluate.responses.hvp is not None:
        raise ValueError("Deployment of second derivatives is unsupported")
    requirements = evaluate.frame_requirements
    if requirements.conditions or requirements.layout != "padded":
        raise ValueError(f"Unsupported deployment inputs: {requirements}")
    if evaluate.target.type != "cpu":
        raise ValueError(f"Whole-frame generation requires CPU, got {evaluate.target}")
    return tuple(
        _compile(
            evaluate,
            sample_frames(
                evaluate.target,
                evaluate.model.get_rcut(),
                len(evaluate.model.get_type_map()),
                periodic=periodic,
            ),
        )
        for periodic in (True, False)
    )
