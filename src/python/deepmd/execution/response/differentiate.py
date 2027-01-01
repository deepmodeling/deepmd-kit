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
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.atomistic.cell import (
    resolved_cells,
    validate_cells,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    Computation,
    DirectValues,
)
from deepmd.dpmodel.conditions.charge_state import (
    bind_folded_charge_spin,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.topology.requirements import (
    has_periodic_topology,
)
from deepmd.execution.geometry.batch import (
    require_padded_grid,
)
from deepmd.execution.geometry.candidates import (
    local_frames,
)
from deepmd.execution.response.curvature import (
    assemble_hessian,
    displaced_positions,
    expand_directions,
    force_difference,
    force_vjp,
)
from deepmd.execution.response.edges import (
    differentiable_geometry,
)
from deepmd.execution.response.request import (
    Request,
    Requirements,
)
from deepmd.execution.response.virial import (
    SiteVirial,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    parameter_gradient_scope,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from deepmd.tensors.array_api import (
    xp_check_all,
)
from deepmd.tensors.device import (
    require_dtype,
)

if TYPE_CHECKING:
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )
    from deepmd.execution.geometry.batch import (
        BatchGraph,
    )
    from deepmd.execution.geometry.frames import (
        GraphPlan,
    )


def _prepare_frames(
    frames: AtomicFrames,
    computation: Computation,
    *,
    geometry_dtype: torch.dtype | None = None,
    batch_graph: bool = False,
) -> AtomicFrames:
    """Expose one explicit frame axis and discard inactive coordinates before AD."""
    positions = frames.positions
    types = frames.atom_types
    cell = frames.cell
    if not positions.is_floating_point():
        raise TypeError(f"Expected floating-point positions, got {positions.dtype}")
    if types.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"Expected integer atom types, got {types.dtype}")
    reciprocal = has_periodic_topology(computation.topologies)
    if cell is not None:
        if cell.is_complex() or cell.dtype == torch.bool:
            raise TypeError(f"Expected a real cell, got {cell.dtype}")
        if reciprocal or not cell.is_floating_point():
            cell = cell.double()
    if computation.neighborhood is not None:
        assert geometry_dtype is not None
        positions = positions.to(geometry_dtype)
        if cell is not None and not reciprocal:
            cell = cell.to(positions.dtype)
        if frames.slot_offsets is not None and not batch_graph:
            raise ValueError("The selected neighborhood requires padded frames")
        if not isinstance(frames.pbc, bool):
            raise ValueError("Group fully periodic and open frames separately")
        if frames.pbc and computation.cutoff is not None:
            require_dtype(positions.device, torch.float64, "Periodic neighbor wrapping")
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
    # Only the selected consumers determine which conditions are read. Include
    # their finite-value checks in the same device reduction as the geometry.
    requested = computation.frame_requirements.conditions
    for name, spec in requested.items():
        supplied = frames.conditions.get(name)
        if supplied is None:
            continue
        if supplied.frame_present is not None or supplied.row_present is not None:
            raise ValueError(f"Resolve missing {name} values before evaluation")
        if name not in ("fparam", "aparam", "grid", "charge_spin"):
            continue
        values = supplied.values
        if (
            not isinstance(values, torch.Tensor)
            or values.device != positions.device
            or values.is_complex()
            or (values.dtype == torch.bool and spec.value_kind != "flag")
        ):
            raise ValueError(f"Expected numeric {name} on {positions.device}")
        if name == "aparam":
            rows = (*types.shape, spec.axes[-1])
            if values.numel() != types.numel() * spec.axes[-1]:
                raise ValueError(
                    f"Expected aparam with shape {rows}, got {values.shape}"
                )
            valid = valid & (
                (types < 0) | torch.isfinite(values.reshape(rows)).all(dim=-1)
            )
        elif name == "fparam":
            valid = valid & torch.isfinite(values).all()
    # The strain pullback multiplies every gradient by its original position.
    # A nonfinite vacant row would contaminate the sum even with zero force.
    real = (types >= 0)[..., None]
    positions = torch.where(real, positions, 0.0)
    valid = valid & torch.isfinite(positions).all(dim=-1)
    conditions = frames.conditions
    # A snapshot load can change the folded state after binding. Validate
    # the original indices before capture and retain them for any dynamic
    # consumer, even when deployment restricts the allowed values.
    source = computation.charge_state_source
    if source is not None and "charge_spin" in requested:
        state = conditions.get("charge_spin")
        rows = bind_folded_charge_spin(
            source, frames.nframes, state.values if state is not None else None
        )
        if state is not None and rows is None:
            conditions = {k: v for k, v in conditions.items() if k != "charge_spin"}
    if "grid" in requested and (query := conditions.get("grid")) is not None:
        # A flat grid is shared across frames only after point segmentation
        # has been resolved by the caller.
        require_padded_grid(frames)
        conditions = {**conditions, "grid": query.values.to(positions.dtype)}
    if computation.magnetic_mask is not None:
        observed = conditions.get("spin")
        if observed is None:
            raise ValueError("Provide spin values for all physical atoms")
        spin = observed.values
        if (
            not isinstance(spin, torch.Tensor)
            or not spin.is_floating_point()
            or spin.device != positions.device
        ):
            raise ValueError(f"Expected floating-point spin on {positions.device}")
        if spin.shape not in (
            positions.shape,
            positions.shape[-2:],
            (1, *positions.shape[-2:]),
        ):
            raise ValueError(
                f"Expected spin with shape {positions.shape} or shared rows, got {spin.shape}"
            )
        # Each frame needs its own derivative even for shared input moments.
        spin = torch.where(real, spin, 0.0)
        valid = valid & torch.isfinite(spin).all(dim=-1)
        conditions = {**conditions, "spin": spin}
    if frames.pbc is True:
        from torch._subclasses.fake_tensor import (
            is_fake,
        )

        if cell.is_cuda and not is_fake(cell):
            # Keep a single device reduction for the entire input, even on
            # a partition with zero atoms. Only ambiguous cells reach the host.
            cells = cell.detach()
            checks = resolved_cells(cells, reciprocal)
            if not (valid.all() & checks.all()):
                validate_cells(cells.cpu(), reciprocal=reciprocal)
            else:
                valid = None
        else:
            validate_cells(cell, reciprocal=reciprocal)
        # The batch graph validates the local lattice at construction.
        if (
            not batch_graph
            and computation.neighborhood is not None
            and cell.dtype != positions.dtype
        ):
            validate_cells(cell.to(positions.dtype))
    if valid is not None:
        xp_check_all(
            valid,
            f"Expected finite positions, moments and active fparam/aparam values with indices in type map {names} or -1",
        )
    if types.is_inference():
        types = types.clone()
    if cell is not None and cell.is_inference():
        cell = cell.clone()
    return replace(
        frames, positions=positions, atom_types=types, cell=cell, conditions=conditions
    )


def _neighborhood(
    computation: Computation,
    frames: AtomicFrames,
    *,
    center: bool,
    prepared: "BatchGraph | None" = None,
    geometries: "list[BatchGraph] | None" = None,
) -> tuple[()] | tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
    """Only the measured geometry contributes contact observations."""
    if computation.neighborhood is None:
        return ()
    if prepared is None:
        graph, nodes, index = computation.neighborhood(local_frames(frames))
    else:
        graph, nodes, index = prepared
    if geometries is not None:
        from deepmd.execution.geometry.batch import (
            BatchGraph,
        )

        geometries.append(BatchGraph(graph, nodes, index))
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


def _gradients(
    source: torch.Tensor,
    variables: dict[str, torch.Tensor],
    *,
    create_graph: bool,
    retain_graph: bool,
    packed: bool,
    sites: SiteVirial | None,
    atomic: torch.Tensor | None,
    valid: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Return negative derivatives with the source components before atom rows.

    Independent frames have distinct variables, so a single pullback may sum
    over frames. Cartesian components require independent pullbacks through
    the same forward graph.
    """
    inputs = tuple(variables.values())
    if sites is not None:
        inputs += sites.leaves

    def pullback(
        value: torch.Tensor, column: int, last: bool
    ) -> dict[str, torch.Tensor]:
        gradients = torch.autograd.grad(
            value,
            inputs,
            create_graph=create_graph,
            retain_graph=create_graph
            or retain_graph
            or not last
            or (sites is not None and sites.needs_moments),
        )
        result = {
            name: -grad
            for name, grad in zip(variables, gradients[: len(variables)], strict=True)
        }
        if sites is not None:
            result["atom_virial"] = sites.distribute(
                gradients[len(variables) :],
                atomic,
                valid,
                column,
                create_graph=create_graph,
            )
        return result

    total = source.sum(dim=0)
    if total.ndim == 0:
        return pullback(total, 0, True)

    components = [
        pullback(value, i, i == len(total) - 1)
        for i, value in enumerate(total.unbind())
    ]
    return {
        name: torch.stack(
            [component[name] for component in components],
            dim=0 if packed and name == "force" else 1,
        )
        for name in components[0]
    }


def _evaluate_at(
    computation: Computation,
    frames: AtomicFrames,
    source: str | None,
    *,
    center: bool,
    coordinates: bool,
    strain: torch.Tensor | None,
    magnetic: bool,
    site: str | None = None,
    prepared: "BatchGraph | None" = None,
    geometries: "list[BatchGraph] | None" = None,
    create_graph: bool,
    retain_graph: bool,
) -> tuple[DirectValues, dict[str, torch.Tensor]]:
    """Differentiate all readouts with respect to the same physical variables."""
    variables = {}
    if coordinates:
        # Masking at the input boundary gives this call its own position tensor.
        variables["force"] = frames.positions
    if magnetic:
        variables["force_mag"] = frames.conditions["spin"].values
    if prepared is not None and torch.is_grad_enabled():
        requested = computation.frame_requirements.conditions
        grid = frames.conditions.get("grid") if "grid" in requested else None
        offsets = computation.site_offsets
        prepared = prepared.reconnect(
            frames.positions,
            strain,
            grid=grid.values if grid is not None else None,
            offsets=offsets(local_frames(frames)) if offsets is not None else None,
        )
    if strain is not None:
        frames = _deform(frames, strain)
        variables["virial"] = strain
    local = _neighborhood(
        computation, frames, center=center, prepared=prepared, geometries=geometries
    )
    sites = None
    if site is not None:
        graph, nodes, index = local
        # The mixed-precision endpoint binding freezes lookup coordinates.
        # The moment weights retain their original geometry for outer gradients.
        physical, centers, edge_centers = computation.virial_geometry(
            frames, graph, index
        )
        graph = differentiable_geometry(graph)
        sites = SiteVirial(
            replace(physical, edge_vec=graph.edge_vec, coord=graph.coord),
            centers,
            edge_centers,
            index=index,
            shape=frames.atom_types.shape,
        )
        values = computation.compute(
            frames, graph, nodes, index, bind_topologies=sites.bind_topologies
        )
    else:
        values = computation.compute(frames, *local)
    if not variables and sites is None:
        return values, {}
    return values, _gradients(
        values.outputs[source],
        variables,
        create_graph=create_graph,
        retain_graph=retain_graph,
        packed=frames.slot_offsets is not None,
        sites=sites,
        atomic=values.outputs.get(site),
        valid=values.output_validity.get(site),
    )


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
    counts: list[int],
    rows: torch.Tensor,
    dtype: torch.dtype,
    create_graph: bool,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Share a Cartesian basis across frames and trim both matrix axes."""
    # The public result has one matrix per frame when their sizes differ.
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


@torch.inference_mode(False)
def evaluate(
    computation: Computation,
    needs: Requirements,
    request: Request,
    frames: AtomicFrames,
    probe: torch.Tensor | None,
    precision: MatmulPrecisionPolicy | None,
    *,
    geometry_dtype: torch.dtype | None = None,
    kernel: Callable[..., DirectValues] | None = None,
    plan: "GraphPlan | None" = None,
    graph_method: str | None = None,
    executor: "ModelExecutor | None" = None,
    frame_program: Callable[..., DirectValues] | None = None,
    prepared_batch: "BatchGraph | None" = None,
    geometries: "list[BatchGraph] | None" = None,
    mat_draws: tuple[torch.Tensor | None, ...] | None = None,
) -> tuple[DirectValues, torch.Tensor | None]:
    """Compute the selected physical responses on a call-local autograd graph."""
    outer = request.parameter_gradients
    retain = bool(outer or request.feature_gradients)
    method = "exact" if needs.hessian is not None else request.hvp_method
    with (
        kernel_target(frames.positions.device),
        torch.set_grad_enabled(retain or needs.source is not None),
        parameter_gradient_scope() if retain else nullcontext(),
        precision.projected(method) if precision is not None else nullcontext(),
    ):
        original = frames.positions
        frames = _prepare_frames(
            frames,
            computation,
            geometry_dtype=geometry_dtype,
            batch_graph=plan is not None,
        )
        positions = frames.positions
        rows = offsets = directions = displaced = None
        if needs.hessian is not None or probe is not None:
            rows, offsets = _real_rows(frames)
        if probe is not None:
            directions = _directions(probe, rows, original)
            if request.step is None:
                directions = directions.to(positions.dtype)
                xp_check_all(torch.isfinite(probe), "Expected finite hvp_probe values")
            else:
                directions = expand_directions(directions, rows, positions)
                displaced = displaced_positions(
                    positions, directions, request.step, original, rows
                )

        if plan is not None:
            from deepmd.execution.geometry.frames import (
                evaluate_frames,
            )

            results = evaluate_frames(
                plan,
                frames,
                computation=computation,
                method=graph_method,
                executor=executor,
                prepared=prepared_batch,
                geometries=geometries,
                rows=rows,
                directions=directions,
                displaced=displaced,
                step=request.step,
                mat_draws=mat_draws,
            )
            return results, offsets if probe is not None else None
        if prepared_batch is not None and computation.neighborhood is None:
            raise ValueError("A frame-only computation cannot consume a graph")

        if kernel is not None:
            args = {}
            if mat_draws is not None:
                args["mat_draws"] = mat_draws
            if probe is not None:
                args["hvp_probe"] = probe
            return kernel(frames, **args), offsets if probe is not None else None

        exact = needs.hessian is not None or (
            probe is not None and request.step is None
        )
        if needs.force is not None or exact:
            positions.requires_grad_(True)
        if needs.force_mag is not None:
            frames.conditions["spin"].values.requires_grad_(True)
        strain = None
        if needs.virial is not None:
            strain = positions.new_zeros((frames.nframes, 3, 3), requires_grad=True)
        if displaced is not None:
            for side in displaced:
                side.requires_grad_(True)
        counts = offsets.diff().tolist() if needs.hessian is not None else None
        program = frame_program or frame_response

        def submit(
            batch: AtomicFrames,
            prepared: "BatchGraph | None",
            records: "list[BatchGraph] | None",
            *,
            center: bool,
        ) -> DirectValues:
            # Keep discrete searches outside the compiled tensor program.
            if (
                frame_program is not None
                and prepared is None
                and computation.neighborhood is not None
            ):
                from deepmd.execution.geometry.batch import (
                    BatchGraph,
                    check_preparable,
                )

                check_preparable(batch)
                with torch.no_grad():
                    prepared = BatchGraph(
                        *computation.neighborhood(local_frames(batch))
                    )
            return program(
                computation,
                needs,
                request,
                batch,
                rows=rows,
                offsets=offsets,
                counts=counts,
                directions=directions if displaced is None else None,
                center=center,
                strain=strain if center else None,
                exact=exact and center,
                retain=retain or frame_program is not None,
                prepared=prepared,
                geometries=records,
            )

        values = DirectValues()
        if (
            needs.center
            or computation.observe_contacts is not None
            or geometries is not None
        ):
            values = submit(frames, prepared_batch, geometries, center=True)
        if displaced is not None:

            def force_at(
                coord: torch.Tensor, sides: "list[BatchGraph]"
            ) -> torch.Tensor:
                side = submit(
                    replace(frames, positions=coord), None, sides, center=False
                )
                return side.outputs["force"].reshape(-1, 3)[rows]

            values.outputs[needs.hvp] = force_difference(
                force_at,
                displaced,
                directions,
                request.step,
                computation,
                frames,
                geometries,
            )
        return values, offsets if probe is not None else None


def frame_response(
    computation: Computation,
    needs: Requirements,
    request: Request,
    frames: AtomicFrames,
    *,
    rows: torch.Tensor | None,
    offsets: torch.Tensor | None,
    counts: list[int] | None,
    directions: torch.Tensor | None,
    center: bool,
    strain: torch.Tensor | None,
    exact: bool,
    retain: bool,
    prepared: "BatchGraph | None" = None,
    geometries: "list[BatchGraph] | None" = None,
) -> DirectValues:
    """Evaluate the selected direct values and all tensor pullbacks together."""
    outer = request.parameter_gradients
    positions = frames.positions
    if not center:
        _, derivatives = _evaluate_at(
            computation,
            frames,
            needs.source,
            center=False,
            prepared=prepared,
            geometries=geometries,
            coordinates=True,
            strain=None,
            magnetic=False,
            create_graph=needs.hvp in outer,
            retain_graph=False,
        )
        return DirectValues(derivatives)
    # === Step 1. Evaluate the direct quantities and their requested derivatives ===
    if needs.center:
        results, derivatives = _evaluate_at(
            computation,
            frames,
            needs.source,
            center=True,
            coordinates=needs.force is not None or exact,
            strain=strain,
            magnetic=needs.force_mag is not None,
            site=needs.site,
            prepared=prepared,
            geometries=geometries,
            create_graph=exact
            or any(
                name in outer
                for name in (
                    needs.force,
                    needs.force_mag,
                    needs.virial,
                    needs.atom_virial,
                )
            ),
            retain_graph=retain,
        )
        if needs.force is not None:
            results.outputs[needs.force] = derivatives["force"]
            results.output_validity[needs.force] = frames.atom_types >= 0
        if needs.force_mag is not None:
            results.outputs[needs.force_mag] = derivatives["force_mag"]
            results.output_validity[needs.force_mag] = computation.magnetic_mask(
                frames.atom_types
            )[..., 0]
        if needs.virial is not None:
            results.outputs[needs.virial] = derivatives["virial"]
        if needs.atom_virial is not None:
            results.outputs[needs.atom_virial] = derivatives["atom_virial"]
            results.output_validity[needs.atom_virial] = frames.atom_types >= 0
    else:
        results = DirectValues()
        if computation.observe_contacts is not None or geometries is not None:
            _neighborhood(
                computation,
                frames,
                center=True,
                prepared=prepared,
                geometries=geometries,
            )
    if not exact and directions is None:
        return results

    # === Step 2. Project the force Jacobian ===
    def project(directions: torch.Tensor) -> torch.Tensor:
        (products,) = force_vjp(
            derivatives["force"],
            (positions,),
            expand_directions(directions, rows, positions),
            needs.hessian in outer or needs.hvp in outer,
        )
        return -products[rows].reshape(len(rows), 3, len(directions))

    if needs.hessian is not None:
        results.outputs[needs.hessian] = _hessian(
            project, offsets, counts, rows, positions.dtype, needs.hessian in outer
        )
    if directions is not None:
        results.outputs[needs.hvp] = project(directions)
    return results
