# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical derivatives of one joint model evaluation."""

from collections.abc import (
    Callable,
)
from contextlib import (
    nullcontext,
)
from dataclasses import (
    replace,
)

import torch

from deepmd.dpmodel.array_api import (
    xp_check_all,
)
from deepmd.dpmodel.computation import (
    Computation,
    DirectValues,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.response import (
    Request,
    Requirements,
)
from deepmd.execution.response.curvature import (
    assemble_hessian,
    force_vjp,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.structures import (
    AtomicFrames,
)


def _prepare_frames(frames: AtomicFrames, computation: Computation) -> AtomicFrames:
    """Expose one explicit frame axis and discard inactive coordinates before AD."""
    positions = frames.positions
    types = frames.atom_types
    cell = frames.cell
    if not positions.is_floating_point():
        raise TypeError(f"Expected floating-point positions, got {positions.dtype}")
    if types.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"Expected integer atom types, got {types.dtype}")
    if computation.neighborhood is not None:
        if frames.slot_offsets is not None:
            raise ValueError("The selected neighborhood requires padded frames")
        if not isinstance(frames.pbc, bool):
            raise ValueError("Group fully periodic and open frames separately")
    if frames.slot_offsets is None:
        if positions.ndim == 2:
            positions = positions.unsqueeze(0)
        if types.ndim == 1:
            types = types.expand(positions.shape[:-1])
    if cell is not None and cell.ndim == 2:
        cell = cell.expand(frames.nframes, 3, 3)
    names = computation.type_map
    valid = types >= -1
    if names is not None:
        if frames.type_map is not None and frames.type_map != names:
            raise ValueError(
                f"Expected atom types in model order {names}, got {frames.type_map}"
            )
        valid = valid & (types < len(names))
    # The strain pullback multiplies every gradient by its original position.
    # A nonfinite vacant row would contaminate the sum even with zero force.
    positions = torch.where((types >= 0)[..., None], positions, 0.0)
    xp_check_all(
        valid & torch.isfinite(positions).all(dim=-1),
        f"Expected finite positions and valid indices in type map {names} or -1",
    )
    if types.is_inference():
        types = types.clone()
    if cell is not None and cell.is_inference():
        cell = cell.clone()
    return replace(frames, positions=positions, atom_types=types, cell=cell)


def _neighborhood(
    computation: Computation, frames: AtomicFrames, *, center: bool
) -> tuple[()] | tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
    """Only the measured geometry contributes contact observations."""
    if computation.neighborhood is None:
        return ()
    graph, nodes, index = computation.neighborhood(
        frames.positions, frames.atom_types, frames.cell if frames.pbc else None
    )
    if center and computation.observe_contacts is not None:
        with torch.no_grad():
            computation.observe_contacts(graph, nodes)
    return graph, nodes, index


def _deform(frames: AtomicFrames, strain: torch.Tensor) -> AtomicFrames:
    """Apply independent frame strains, keeping Cartesian moments fixed."""
    positions, cell = frames.positions, frames.cell
    if frames.slot_offsets is None:
        displaced = positions + positions @ strain.mT
    else:
        per_atom = torch.repeat_interleave(
            strain, frames.slot_offsets.diff(), dim=0, output_size=len(positions)
        )
        displaced = positions + (per_atom @ positions.unsqueeze(-1)).squeeze(-1)
    if cell is not None:
        cell = cell + cell @ strain.to(cell.dtype).mT
    return replace(frames, positions=displaced, cell=cell)


def _evaluate_at(
    computation: Computation,
    frames: AtomicFrames,
    source: str | None,
    *,
    center: bool,
    coordinates: bool,
    deformation: bool,
    create_graph: bool,
    retain_graph: bool,
) -> tuple[DirectValues, torch.Tensor | None, torch.Tensor | None]:
    """Differentiate all readouts with respect to the same physical variables."""
    variables = []
    if coordinates:
        # Masking at the input boundary gives this call its own position tensor.
        variables.append(frames.positions.requires_grad_(True))
    if deformation:
        strain = frames.positions.new_zeros((frames.nframes, 3, 3), requires_grad=True)
        frames = _deform(frames, strain)
        variables.append(strain)
    local = _neighborhood(computation, frames, center=center)
    values = computation.compute(frames, *local)
    if not variables:
        return values, None, None
    # Frames are independent and each has its own positions and strain.
    gradients = torch.autograd.grad(
        values.outputs[source].sum(),
        variables,
        create_graph=create_graph,
        retain_graph=create_graph or retain_graph,
    )
    force = -gradients[0] if coordinates else None
    virial = -gradients[-1] if deformation else None
    return values, force, virial


def _real_rows(frames: AtomicFrames) -> tuple[torch.Tensor, torch.Tensor]:
    """Map compact Cartesian directions to physical slots and frame boundaries."""
    real = frames.atom_types.reshape(-1) >= 0
    rows = torch.nonzero(real, as_tuple=True)[0]
    if frames.slot_offsets is None:
        counts = real.view(frames.nframes, -1).sum(dim=1)
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    else:
        prefix = torch.cat((rows.new_zeros(1), real.cumsum(0)))
        offsets = prefix[frames.slot_offsets]
    return rows, offsets


def _hessian(
    project: Callable[[torch.Tensor], torch.Tensor],
    offsets: torch.Tensor,
    rows: torch.Tensor,
    dtype: torch.dtype,
    create_graph: bool,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Share a Cartesian basis across frames and trim both matrix axes."""
    # The public result has one matrix per frame when their sizes differ.
    counts = offsets.diff().tolist()
    width = max(counts)
    if width == 0:
        return torch.empty((len(counts), 0, 0), device=rows.device, dtype=dtype)
    index = torch.arange(rows.numel(), dtype=torch.int64, device=rows.device)
    uniform = min(counts) == width
    if not uniform:
        frame = torch.repeat_interleave(offsets.diff(), output_size=rows.numel())
        index = index + frame * width - offsets[frame]
    matrix = assemble_hessian(
        project, index, len(counts), width, dtype, create_graph=create_graph
    )
    if uniform:
        return matrix
    return tuple(matrix[i, : 3 * n, : 3 * n] for i, n in enumerate(counts))


def _directions(
    probe: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Validate probe columns before any observation of the central geometry."""
    if (
        probe.ndim != 3
        or probe.shape[:2] != (len(rows), 3)
        or probe.shape[2] == 0
        or probe.dtype != positions.dtype
        or probe.device != positions.device
    ):
        raise ValueError(
            f"Expected hvp_probe with shape ({len(rows)}, 3, K > 0) on "
            f"{positions.device} in {positions.dtype}, got {probe.shape} "
            f"on {probe.device} in {probe.dtype}"
        )
    return probe.movedim(-1, 0)


def _expand(
    directions: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Scatter K directions to slots without changing the identity of an atom."""
    packed = directions.new_zeros((len(directions), positions.numel() // 3, 3))
    return packed.index_copy(1, rows, directions).view(
        len(directions), *positions.shape
    )


def _displacements(
    positions: torch.Tensor, directions: torch.Tensor, step: float
) -> tuple[torch.Tensor, torch.Tensor]:
    delta = step * directions
    minus, plus = positions - delta, positions + delta
    vanished = (directions != 0) & ((minus == positions) | (plus == positions))
    xp_check_all(
        ~vanished & torch.isfinite(minus) & torch.isfinite(plus),
        "Expected finite, distinguishable displacements at the input precision",
    )
    return minus, plus


def _force_difference(
    computation: Computation,
    frames: AtomicFrames,
    source: str,
    rows: torch.Tensor,
    displaced: tuple[torch.Tensor, torch.Tensor],
    step: float,
    create_graph: bool,
) -> torch.Tensor:
    """Evaluate both displaced configurations, rebuilding each neighborhood."""

    def force_at(positions: torch.Tensor) -> torch.Tensor:
        _, force, _ = _evaluate_at(
            computation,
            replace(frames, positions=positions),
            source,
            center=False,
            coordinates=True,
            deformation=False,
            create_graph=create_graph,
            retain_graph=False,
        )
        return force.reshape(-1, 3)[rows]

    minus, plus = displaced
    products = [
        (force_at(left) - force_at(right)) / (2 * step)
        for left, right in zip(minus.unbind(), plus.unbind(), strict=True)
    ]
    return torch.stack(products, dim=-1)


@torch.inference_mode(False)
def evaluate(
    computation: Computation,
    needs: Requirements,
    request: Request,
    frames: AtomicFrames,
    probe: torch.Tensor | None,
    precision: MatmulPrecisionPolicy | None,
) -> tuple[DirectValues, torch.Tensor | None]:
    """Compute the selected physical responses on a call-local autograd graph."""
    outer = request.parameter_gradients
    retain = bool(outer or request.feature_gradients)
    method = "exact" if needs.hessian is not None else request.hvp_method
    with (
        torch.set_grad_enabled(retain or needs.source is not None),
        precision.projected(method) if precision is not None else nullcontext(),
    ):
        frames = _prepare_frames(frames, computation)
        positions = frames.positions
        if needs.hessian is not None or probe is not None:
            rows, offsets = _real_rows(frames)
        if probe is not None:
            directions = _directions(probe, rows, positions)
            if request.step is None:
                xp_check_all(torch.isfinite(probe), "Expected finite hvp_probe values")
            else:
                displaced = _displacements(
                    positions, _expand(directions, rows, positions), request.step
                )

        # === Step 1. Evaluate the central energy and its requested derivatives ===
        exact = needs.hessian is not None or (
            probe is not None and request.step is None
        )
        if needs.center:
            results, force, virial = _evaluate_at(
                computation,
                frames,
                needs.source,
                center=True,
                coordinates=needs.force is not None or exact,
                deformation=needs.virial is not None,
                create_graph=exact or needs.force in outer or needs.virial in outer,
                retain_graph=retain,
            )
            if needs.force is not None:
                results.outputs[needs.force] = force
                results.output_validity[needs.force] = frames.atom_types >= 0
            if needs.virial is not None:
                results.outputs[needs.virial] = virial
        else:
            results = DirectValues()
            if computation.observe_contacts is not None:
                _neighborhood(computation, frames, center=True)
        if not exact and probe is None:
            return results, None

        # === Step 2. Project the force Jacobian or evaluate displaced forces ===
        def project(directions: torch.Tensor) -> torch.Tensor:
            (products,) = force_vjp(
                force,
                (positions,),
                _expand(directions, rows, positions),
                needs.hessian in outer or needs.hvp in outer,
            )
            return -products[rows].reshape(len(rows), 3, len(directions))

        if needs.hessian is not None:
            results.outputs[needs.hessian] = _hessian(
                project, offsets, rows, positions.dtype, needs.hessian in outer
            )
        if probe is None:
            return results, None
        if request.step is None:
            hvp = project(directions)
        else:
            hvp = _force_difference(
                computation,
                frames,
                needs.source,
                rows,
                displaced,
                request.step,
                needs.hvp in outer,
            )
        results.outputs[needs.hvp] = hvp
        return results, offsets
