# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile selected tensor calculations with their physical derivatives."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from functools import (
    partial,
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
    layout: str
    neighbor_slots: tuple[int, ...] | None
    neighbor_names: tuple[str, ...]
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
    """Vary the slot width independently of the real atom count."""
    target = evaluate.target.device
    calculation = evaluate.computation
    cutoff = calculation.cutoff
    type_count = len(calculation.type_map) if calculation.type_map is not None else 1
    minimum = calculation.min_frame_size
    maximum = calculation.max_frame_size
    if maximum is not None and maximum < minimum:
        raise ValueError(f"Insufficient frame capacity for {minimum} real atoms")
    capacity = max(4, minimum + 1)
    width = capacity - int(verify)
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
    extra = capacity - positions.shape[1]
    if extra > 0:
        steps = torch.arange(1, extra + 1, device=target, dtype=dtype)
        positions = torch.cat((positions, positions[:, -1:] + steps[:, None]), dim=1)
    indices = torch.arange(2 * capacity, device=target, dtype=torch.int64)
    types = indices.reshape(2, capacity) % type_count
    slots = evaluate.neighbor_slots
    if slots is not None and len(slots) > 1:
        # Include a source type with a physical column even for sparse quotas.
        types[:, 1] = max(range(len(slots)), key=slots.__getitem__)
    if maximum is not None:
        types[:, maximum:] = -1
    cell = None
    if periodic:
        precision = evaluate.frame_requirements.precision.get("cell")
        cell_dtype = getattr(torch, precision) if precision else dtype
        cell = torch.eye(3, device=target, dtype=cell_dtype).repeat(2, 1, 1)
        side = (2 * cutoff if cutoff is not None else 4.0) + extra * scale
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
                    frames,
                    atom_types=torch.where(
                        frames.atom_types >= 0, frames.atom_types % (len(types) - 1), -1
                    ),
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
    """Use a different slot width from the trace to catch specialization."""
    return _conditioned_frames(
        sample_frames(evaluate, periodic=periodic, verify=True),
        evaluate,
        evaluate.computation.fixed_charge_spin,
    )


def _selected_args(
    frames: AtomicFrames, slots: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Leave holes before a directed image in the last column of its segment."""
    types = frames.atom_types
    nf, width = types.shape
    count = sum(slots)
    offsets = (
        torch.arange(nf * width + 1, dtype=torch.int64, device=types.device) * count
    )
    source = types.new_full((nf * width * count,), -1)
    shifts = types.new_zeros((source.numel(), 3))
    # Connect successive atoms in each sample, leaving the last center empty.
    dst = torch.arange(nf * width, dtype=torch.int64, device=types.device).view(
        nf, width
    )[:, :-1]
    capacities = types.new_tensor(slots)
    kinds = types[:, 1:].clamp_min(0) if len(slots) > 1 else torch.zeros_like(dst)
    column = capacities.cumsum(0)[kinds] - 1
    present = (types[:, :-1] >= 0) & (types[:, 1:] >= 0) & (capacities[kinds] > 0)
    index = (dst * count + column)[present]
    source[index] = (dst + 1)[present]
    if frames.pbc:
        delta = frames.positions[:, :-1] - frames.positions[:, 1:]
        sides = frames.cell.diagonal(dim1=1, dim2=2)[:, None]
        shifts[index] = (delta / sides).round()[present].long()
    return offsets, source, shifts


def verification_neighbors(
    evaluate: Evaluator, frames: AtomicFrames
) -> dict[str, torch.Tensor]:
    """Supply the ordered neighborhood inputs for a complete sample batch."""
    if evaluate.target.layout == "padded":
        return {}
    if evaluate.neighbor_slots is not None:
        args = _selected_args(frames, evaluate.neighbor_slots)
    else:
        args = _candidate_args(frames, evaluate)
    return dict(zip(evaluate.neighbor_specs, args, strict=True))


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


def reference_outputs(
    evaluate: Evaluator, frames: AtomicFrames, rows: dict[str, torch.Tensor]
) -> ModelOutputs:
    """Evaluate the selected equations with their precision and no kernel substitutions."""
    from deepmd.execution.runtime.precision import (
        evaluation_amp,
    )

    calculation = evaluate.computation
    with torch_operators_only(), evaluation_amp(evaluate.amp):
        if evaluate.amp and hasattr(calculation.compute, "bind_functions"):
            from deepmd.execution.kernels.matching.operations import (
                choose,
            )

            compute = calculation.compute.bind_functions(
                partial(choose, reference=True)
            )
            evaluate = replace(
                evaluate, computation=replace(calculation, compute=compute)
            )
        return evaluate(frames, **rows)


def _verification(
    evaluate: Evaluator, periodic: bool
) -> tuple[AtomicFrames, ModelOutputs, tuple[torch.Tensor, ...]]:
    """Check complete coverage by search and physical slots by direct replay."""
    check = verification_frames(evaluate, periodic=periodic)
    neighbors = verification_neighbors(evaluate, check)
    if evaluate.target.layout == "selected":
        reference = reference_outputs(evaluate, check, neighbors)
    else:
        whole_frame = replace(evaluate.target, layout="padded")
        reference = reference_outputs(replace(evaluate, target=whole_frame), check, {})
    return check, reference, tuple(neighbors.values())


def _compile(
    evaluate: Evaluator,
    equations: Evaluator,
    frames: AtomicFrames,
    fixed: tuple[int, int] | None,
) -> Program:
    from deepmd.execution.compile.aoti import (
        compile_program,
    )

    domain = evaluate.target.layout == "domain"
    rows = verification_neighbors(evaluate, frames)
    neighbor_names = tuple(rows)
    neighbors = tuple(rows.values())
    if domain:
        from deepmd.execution.exchange.domain import (
            DomainProgram,
        )

        # The number of owned centers is independent of the number of rows.
        offsets, source, shifts, *ids = neighbors
        end = int(offsets[-2])
        neighbors = (offsets[:-1], source[:end], shifts[:end], *ids)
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
            shares = evaluate._local(batch, **inputs)
            return {
                **shares.values,
                **{f"valid:{name}": mask for name, mask in shares.validity.items()},
            }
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

    check, reference, check_neighbors = _verification(equations, frames.pbc)
    # Bound the frame axis of complete batches or the row axis of a domain.
    # Independent finite maxima on both axes overflow in the product for
    # the packed node count used by data-dependent selections.
    limit = torch.iinfo(torch.int64).max // (3 * frames.positions.element_size())
    nframes = 1 if domain else torch.export.Dim("frames", min=1, max=limit)
    minimum = 0 if domain else max(1, evaluate.computation.min_frame_size)
    # A frame needs a slot for each real atom, but vacancies can extend
    # its storage beyond any upper bound on the number of real atoms.
    natoms = torch.export.Dim("atoms", min=minimum, max=limit if domain else None)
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
        if "stable_ids" in neighbor_names:
            shapes.append({0: nframes, 1: natoms})
    for name in names:
        args.append(frames.conditions[name].values)
        spec = evaluate.frame_requirements.conditions[name]
        shape = {0: nframes}
        if spec.row_axis is not None:
            shape[1] = torch.export.Dim("points", min=1) if name == "grid" else natoms
        shapes.append(shape)
    with bind_boundary(evaluate, periodic=frames.pbc):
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


def deployment_programs(evaluate: Evaluator, source: Evaluator) -> tuple[Program, ...]:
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
            check, reference, neighbors = _verification(source, periodic)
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
                    layout=evaluate.target.layout,
                    neighbor_slots=evaluate.neighbor_slots,
                    neighbor_names=tuple(evaluate.neighbor_specs),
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
            source,
            _conditioned_frames(
                sample_frames(evaluate, periodic=periodic),
                evaluate,
                fixed,
            ),
            fixed,
        )
        for periodic in boundaries
    )
