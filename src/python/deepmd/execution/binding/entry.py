# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile selected tensor calculations with their physical derivatives."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.reciprocal import (
    bind_boundary,
)
from deepmd.execution.kernels.matching.composition import (
    Installed,
)
from deepmd.execution.kernels.matching.registration import (
    torch_operators_only,
)

if TYPE_CHECKING:
    from deepmd.atomistic.quantities import (
        ModelOutputs,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )


@dataclass(frozen=True, slots=True)
class Program:
    """An executable and the independent input and result used for verification."""

    data: bytes | None
    frames: AtomicFrames
    reference: ModelOutputs
    fixed_charge_spin: tuple[int, int] | None
    used_state: frozenset[str]
    requirements: FrameRequirements
    type_map: tuple[str, ...] | None
    cutoff: float | None
    bounded_neighbors: bool
    neighbors: tuple[torch.Tensor, ...] = ()
    operator: str | None = None
    operators: tuple[str, ...] = ()
    constants: tuple[torch.Tensor, ...] = ()
    single_precision: frozenset[str] = frozenset()
    min_frame_size: int = 0
    max_frame_size: int | None = None
    exchange: dict[str, str] | None = None
    remote_sources: bool = False


def sample_frames(
    evaluate: Evaluator, *, periodic: bool, verify: bool = False
) -> AtomicFrames:
    """Construct trace and verification inputs within the site's width limits."""
    target = evaluate.target.device
    calculation = evaluate.computation
    cutoff = calculation.cutoff
    type_count = len(calculation.type_map) if calculation.type_map is not None else 1
    minimum = max(1, calculation.min_frame_size)
    width = min(4, calculation.max_frame_size or 4)
    if width < minimum:
        raise ValueError(f"Insufficient frame capacity for {minimum} real atoms")
    if verify and width > minimum:
        width -= 1
    if (cutoff is not None and cutoff <= 0) or type_count < 1:
        raise ValueError(
            "Expected a positive cutoff and a nonempty type map when given"
        )
    scale = 1.0 if cutoff is None else min(cutoff / 2, 1.5)
    dtype = evaluate.target.geometry_dtype
    if dtype is None:
        precision = evaluate.frame_requirements.precision.get("positions", "float64")
        dtype = getattr(torch, precision)
    positions = torch.tensor(
        [
            [[0.1, 0.3, 0.2], [0.8, 0.5, 0.6], [1.1, 1.3, 0.7], [1.5, 0.4, 0.9]],
            [[0.2, 0.4, 0.1], [0.6, 0.3, 0.5], [1.2, 0.9, 1.1], [1.9, 0.7, 1.3]],
        ],
        dtype=dtype,
        device=target,
    )
    types = torch.arange(8, device=target, dtype=torch.int64).reshape(2, 4) % type_count
    cell = None
    if periodic:
        precision = evaluate.frame_requirements.precision.get("cell")
        cell_dtype = getattr(torch, precision) if precision else dtype
        cell = torch.eye(3, device=target, dtype=cell_dtype).repeat(2, 1, 1)
        side = 2 * cutoff if cutoff is not None else 4.0
        cell *= side
        positions[1, 2, 0] = side / scale - 0.4
    return AtomicFrames(
        (positions[:, :width] * scale).contiguous(),
        types[:, :width].contiguous(),
        pbc=periodic,
        cell=cell,
    )


def _conditioned_frames(
    frames: AtomicFrames, evaluate: Evaluator, charge_spin: tuple[int, int] | None
) -> AtomicFrames:
    """Supply nonuniform conditions, respecting a previously fixed state."""
    values = {}
    positions = frames.positions
    sizes = {"xyz": 3, "atom": positions.shape[1]}
    for name, spec in evaluate.frame_requirements.conditions.items():
        if name == "first_atom_type":
            values[name] = frames.atom_types[:, :1].contiguous()
        elif name == "grid":
            # The final type labels queries and cannot be a neighbor source.
            types = evaluate.computation.type_map
            if types is not None:
                frames = replace(
                    frames, atom_types=frames.atom_types % (len(types) - 1)
                )
            values[name] = positions[:, :2] + positions.new_tensor([0.5, 0.2, 0.7])
        elif name == "charge_spin":
            pairs = (
                [charge_spin, charge_spin]
                if charge_spin is not None
                else [[0, 1], [1, 2]]
            )
            values[name] = torch.tensor(
                pairs, device=positions.device, dtype=torch.int64
            )
        else:
            shape = (frames.nframes, *(sizes.get(axis, axis) for axis in spec.axes))
            precision = evaluate.frame_requirements.precision.get(name)
            dtype = getattr(torch, precision) if precision else positions.dtype
            rows = positions.new_ones(shape, dtype=dtype)
            rows[0] *= 0.5
            values[name] = rows
    if evaluate.target.layout == "domain":
        return replace(
            frames,
            positions=frames.positions[:1],
            atom_types=frames.atom_types[:1],
            cell=None if frames.cell is None else frames.cell[:1],
            conditions={key: value[:1] for key, value in values.items()},
        )
    return replace(frames, conditions=values)


def verification_frames(evaluate: Evaluator, *, periodic: bool) -> AtomicFrames:
    """Use a different atom count from the trace to catch specialization."""
    return _conditioned_frames(
        sample_frames(evaluate, periodic=periodic, verify=True),
        evaluate,
        evaluate.computation.fixed_charge_spin,
    )


def _candidate_args(
    frames: AtomicFrames, evaluate: Evaluator
) -> tuple[torch.Tensor, ...]:
    radius = evaluate.computation.cutoff
    assert radius is not None
    if evaluate.computation.site_offsets is not None:
        offset = evaluate.computation.site_offsets(frames)
        radius += 2 * torch.linalg.vector_norm(offset, dim=-1).max().item()
    args = build_candidates(frames, radius)
    if not evaluate.computation.bounded_neighbors:
        return args
    ids = torch.arange(
        frames.positions.shape[1], device=evaluate.target.device, dtype=torch.int64
    )
    return (*args, ids.repeat(frames.nframes, 1))


def _verification(
    evaluate: Evaluator, periodic: bool
) -> tuple[AtomicFrames, ModelOutputs, tuple[torch.Tensor, ...]]:
    """Compare each layout with the independently searched whole frame."""
    check = verification_frames(evaluate, periodic=periodic)
    whole_frame = replace(evaluate.target, layout="padded")
    with torch_operators_only():
        reference = replace(evaluate, target=whole_frame)(check)
    neighbors = (
        _candidate_args(check, evaluate) if evaluate.target.layout != "padded" else ()
    )
    return check, reference, neighbors


def _compile(
    evaluate: Evaluator,
    frames: AtomicFrames,
    fixed: tuple[int, int] | None,
) -> Program:
    from deepmd.execution.compile.aoti import (
        compile_program,
    )

    domain = evaluate.target.layout == "domain"
    candidates = evaluate.target.layout != "padded"
    neighbors = _candidate_args(frames, evaluate) if candidates else ()
    if domain:
        from deepmd.execution.exchange.domain import (
            DomainProgram,
        )

        # The number of owned centers is independent of the number of rows.
        offsets, source, shifts, *ids = neighbors
        end = int(offsets[-2])
        neighbors = (offsets[:-1], source[:end], shifts[:end], *ids)
    neighbor_names = tuple(
        name for name in evaluate.input_specs if name not in ("frames", "partition")
    )
    start = int(frames.pbc)
    stop = start + len(neighbors)
    names = tuple(
        name for name in frames.conditions if name != "charge_spin" or fixed is None
    )

    def calculate(
        positions: torch.Tensor, atom_types: torch.Tensor, *extra: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        cell = extra[0] if frames.pbc else None
        conditions = dict(zip(names, extra[stop:], strict=True))
        if fixed is not None:
            conditions["charge_spin"] = (
                frames.conditions["charge_spin"]
                .values[:1]
                .expand(positions.shape[0], -1)
            )
        batch = AtomicFrames(
            positions, atom_types, pbc=frames.pbc, cell=cell, conditions=conditions
        )
        inputs = dict(zip(neighbor_names, extra[start:stop], strict=True))
        if domain:
            inputs["exchange"] = DomainProgram(
                inputs["offsets"].shape[0] - 1, positions.shape[1]
            )
        outputs = evaluate._local(batch, **inputs)
        masks = {
            f"valid:{name}": mask
            for name in outputs
            if (mask := outputs.validity_mask(name)) is not None
        }
        contributors = {
            f"contributors:{name}": mask
            for name in outputs
            if (mask := outputs.contributions(name)) is not None
        }
        return {**outputs, **masks, **contributors}

    check, reference, check_neighbors = _verification(evaluate, frames.pbc)
    evaluate = bind_boundary(evaluate, periodic=frames.pbc)
    # Bound the frame axis of complete batches or the row axis of a domain.
    # Independent finite maxima on both axes overflow in the product for
    # the packed node count used by data-dependent selections.
    limit = torch.iinfo(torch.int64).max // (3 * frames.positions.element_size())
    nframes = 1 if domain else torch.export.Dim("frames", min=1, max=limit)
    minimum = 0 if domain else max(1, evaluate.computation.min_frame_size)
    maximum = limit if domain else evaluate.computation.max_frame_size
    natoms = (
        torch.export.Dim.STATIC
        if maximum == minimum
        else torch.export.Dim("atoms", min=minimum, max=maximum)
    )
    args = [frames.positions, frames.atom_types]
    shapes = [{0: nframes, 1: natoms}, {0: nframes, 1: natoms}]
    if frames.cell is not None:
        args.append(frames.cell)
        shapes.append({0: nframes})
    if neighbors:
        args.extend(neighbors)
        # Every directed edge supplies a contiguous int64 image triplet.
        # Its byte span must fit the signed storage index used by PyTorch.
        shifts = neighbors[2]
        row_bytes = shifts.shape[1] * shifts.element_size()
        edges = torch.export.Dim(
            "edges", min=0, max=torch.iinfo(torch.int64).max // row_bytes
        )
        boundaries = torch.export.Dim(
            "offsets", min=1 if domain else 2, max=limit + 1 if domain else None
        )
        shapes.extend([{0: boundaries}, {0: edges}, {0: edges}])
        if len(neighbors) == 4:
            shapes.append({0: nframes, 1: natoms})
    for name in names:
        args.append(frames.conditions[name].values)
        spec = evaluate.frame_requirements.conditions[name]
        shape = {0: nframes}
        if spec.row_axis is not None:
            shape[1] = torch.export.Dim("points", min=1) if name == "grid" else natoms
        shapes.append(shape)
    return compile_program(
        calculate,
        tuple(args),
        tuple(shapes),
        evaluate,
        input_names=(
            "positions",
            "atom_types",
            *(("cell",) if frames.pbc else ()),
            *neighbor_names,
            *names,
        ),
        check=check,
        reference=reference,
        fixed=fixed,
        neighbors=check_neighbors,
    )


def deployment_programs(evaluate: Evaluator) -> tuple[Program, ...]:
    """Compile the supported boundaries of one selected layout."""
    request = evaluate.request
    if request.features or request.parameter_gradients or request.feature_gradients:
        raise ValueError("Features and parameter gradients require a .pt source")
    if evaluate.responses.hessian is not None or evaluate.responses.hvp is not None:
        raise ValueError("Deployment of second derivatives is unsupported")
    requirements = evaluate.frame_requirements
    if requirements.layout != "padded":
        raise ValueError(f"Unsupported deployment inputs: {requirements}")
    fixed = evaluate.computation.fixed_charge_spin
    if fixed is not None:
        from deepmd.atomistic.charge_state import (
            validate_charge_state,
        )

        if "charge_spin" not in requirements.conditions:
            raise ValueError("The selected calculation does not accept charge_spin")
        fixed = tuple(int(x) for x in validate_charge_state(fixed))
    programs = []
    kernel = evaluate.kernel
    evaluate = replace(evaluate, kernel=None)
    boundaries = evaluate.computation.boundaries
    if isinstance(kernel, Installed):
        constants = kernel.constants()
        storage = {value.data_ptr() for value in constants if value.numel()}
        used = frozenset(
            name
            for name, value in evaluate.model.state_dict().items()
            if isinstance(value, torch.Tensor) and value.data_ptr() in storage
        )
        for periodic in boundaries:
            check, reference, neighbors = _verification(evaluate, periodic)
            programs.append(
                Program(
                    None,
                    check,
                    reference,
                    fixed,
                    used,
                    evaluate.frame_requirements,
                    evaluate.computation.type_map,
                    evaluate.computation.cutoff,
                    evaluate.computation.bounded_neighbors,
                    neighbors=neighbors,
                    operator=kernel.operator,
                    constants=constants,
                    single_precision=evaluate.computation.single_precision_outputs,
                    min_frame_size=evaluate.computation.min_frame_size,
                    max_frame_size=evaluate.computation.max_frame_size,
                )
            )
        return tuple(programs)
    return tuple(
        _compile(
            evaluate,
            _conditioned_frames(
                sample_frames(evaluate, periodic=periodic),
                evaluate,
                fixed,
            ),
            fixed,
        )
        for periodic in boundaries
    )
