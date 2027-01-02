# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometry, conditions and requested outputs for graph models."""

from collections.abc import (
    Callable,
    Iterator,
)
from contextlib import (
    contextmanager,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import array_api_compat
import torch

from deepmd.atomistic.cell import (
    validate_cells,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.conditions.charge_state import (
    bind_model_charge_spin,
)
from deepmd.dpmodel.conditions.inputs import (
    _check_atom_conditions,
    bind_frame_parameters,
)
from deepmd.dpmodel.definition.precision import (
    coordinate_dtype,
    energy_dtype,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    OutputRequest,
    translate_output,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    grid_input_coordinates,
    topology_cell,
)
from deepmd.dpmodel.neighbor.topology.requirements import (
    has_periodic_topology,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
    build_batch_graph,
)
from deepmd.execution.geometry.layout import (
    SELECTION_FIELDS,
    graph_fields,
)
from deepmd.execution.response.curvature import (
    assemble_hessian,
    expand_directions,
    force_difference,
    physical_hessians,
)
from deepmd.execution.response.edges import (
    force_dtype,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)

if TYPE_CHECKING:
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.composition.evaluation.computation import (
        Computation,
        DirectValues,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        RowExchange,
    )
    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )

_HESSIAN_AXIS_ERROR = "A full Hessian requires a rectangular atom axis."


def frame_parameters(
    model: torch.nn.Module,
    coord: torch.Tensor,
    nframes: int,
    fparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Supply per-frame defaults before tracing and every compiled call.

    FX specializes on the presence of each optional tensor. Dynamo also
    guards its strides, so the rows broadcast from a default must have
    the same contiguous layout as the rows supplied by a dataset.
    """

    def broadcast(
        value: torch.Tensor | list[float] | None, dim: int
    ) -> torch.Tensor | None:
        if value is None:
            return None
        rows = (
            value.to(dtype=coord.dtype, device=coord.device)
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, dtype=coord.dtype, device=coord.device)
        )
        return rows.reshape(-1, dim).expand(nframes, -1).contiguous()

    if (dim := model.get_dim_fparam()) > 0:
        fparam = broadcast(
            fparam if fparam is not None else model.get_default_fparam(), dim
        )
    if (dim := model.get_dim_chg_spin()) > 0:
        charge_spin = broadcast(
            charge_spin if charge_spin is not None else model.get_default_chg_spin(),
            dim,
        )
    return fparam, charge_spin


class GraphCall(NamedTuple):
    """Tensor output keys and physical responses at a single geometry."""

    model: torch.nn.Module
    request: frozenset[str] | None
    fields: OutputRequest
    mask_only: bool = False
    sites: Callable | None = None
    observe: Callable | None = None
    # An unrestricted pullback shares its trace with a direct graph call.
    gradients: frozenset[str] | None = None

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        request: frozenset[str] | None = None,
        do_atomic_virial: bool = False,
        magnetic: bool = False,
        second_derivatives: bool = False,
    ) -> "GraphCall":
        """Resolve a direct graph call from the model's public field names."""
        fields = model.atomic_output_def().request(
            request,
            model_output_kind(model),
            do_atomic_virial=do_atomic_virial,
            magnetic=magnetic,
            second_derivatives=second_derivatives,
        )
        mask_only = (
            not magnetic
            and not second_derivatives
            and request is not None
            and request.issubset({"mask"})
        )
        from deepmd.execution.kernels.matching.operations import (
            choose,
        )

        return cls(
            model,
            request,
            fields,
            mask_only,
            model.atomic_model.bind_functions(choose),
            model.atomic_model.observe_contacts if model.training else None,
        )


class GraphPlan(NamedTuple):
    """Outputs on the original frame and the calls at each distinct geometry."""

    model: torch.nn.Module
    request: frozenset[str]
    center: GraphCall
    displaced: GraphCall | None


def graph_plan(evaluate: "Evaluator", sites: Callable) -> GraphPlan:
    """Lower resolved physical responses to the compact graph tensor layout.

    The graph program names response slots by their physical operation. Public
    names can include a source prefix, or be unrelated direct property names.
    """
    model, needs = evaluate.model, evaluate.responses
    request = evaluate.request
    names = frozenset(request.outputs)
    direct = names.difference(model.responses)
    atomic = {name for name in direct if model.output_specs[name].row_axis is not None}
    fields = OutputRequest(
        atomic=bool(atomic),
        reduced=bool(direct - atomic),
        force=needs.force is not None,
        virial=needs.virial is not None or needs.atom_virial is not None,
        atom_virial=needs.atom_virial is not None,
        magnetic=needs.force_mag is not None,
        second=needs.hessian is not None
        or (needs.hvp is not None and request.step is None),
    )
    keys = direct.union(model.responses[name].kind for name in names - direct)
    gradients = frozenset(
        name if name in direct else model.responses[name].kind
        for name in request.parameter_gradients
    )
    if fields.magnetic:
        keys = keys | {"mask_mag"}
    if request.step is not None:
        keys = keys - {"hvp"}
        gradients = gradients - {"hvp"}
    # The compiled graph returns a force pullback for each Hessian direction.
    if "hessian" in gradients:
        gradients = (gradients - {"hessian"}) | {"hvp"}
    center = GraphCall(
        model,
        keys,
        fields,
        mask_only=not needs.center,
        sites=sites,
        observe=evaluate.computation.observe_contacts,
        gradients=None if gradients == keys else gradients,
    )
    displaced = None
    if request.step is not None:
        displaced = GraphCall(
            model,
            frozenset({"force"}),
            fields=OutputRequest(
                atomic=False,
                reduced=False,
                force=True,
                virial=False,
                atom_virial=False,
                magnetic=False,
                second=False,
            ),
            sites=sites,
            gradients=None if needs.hvp in request.parameter_gradients else frozenset(),
        )
    return GraphPlan(model, names, center, displaced)


class GraphInputs(NamedTuple):
    """Physical graph and conditions on its frame and atom axes."""

    graph: NeighborGraph
    atype: torch.Tensor
    spin: torch.Tensor | None = None
    fparam: torch.Tensor | None = None
    aparam: torch.Tensor | None = None
    charge_spin: torch.Tensor | None = None

    @property
    def external_precision(self) -> torch.dtype | None:
        """Restore the input precision of live and exported predictions.

        Ranked and molecular searches receive double-precision positions
        independently of the working precision of the selected endpoints.
        """
        if self.graph.selection is not None or self.graph.coord is not None:
            return torch.float64
        return None

    def named_tensors(
        self, *, magnetic: bool = True
    ) -> Iterator[tuple[str, torch.Tensor | None]]:
        """Read each program slot from its owner, including absent conditions."""
        graph = self.graph
        fields = graph_fields(
            magnetic=magnetic,
            ranked=graph.selection is not None,
            molecular=graph.coord is not None,
        )
        for name in fields:
            if name in self._fields:
                yield name, getattr(self, name)
            elif name in SELECTION_FIELDS:
                yield name, getattr(graph.selection, name)
            else:
                yield name, getattr(graph, name)

    def tensor_args(self, *, magnetic: bool = True) -> tuple[torch.Tensor | None, ...]:
        """Flatten only the tensor fields of the selected program signature."""
        return tuple(value for _, value in self.named_tensors(magnetic=magnetic))

    @classmethod
    def from_tensor_args(
        cls,
        args: tuple[torch.Tensor | None, ...],
        *,
        magnetic: bool = True,
        limit: int | None = None,
        molecular: bool = False,
        preserve_holes: bool = False,
        destination_sorted: bool = False,
    ) -> "GraphInputs":
        """Reconstruct the physical graph at the boundary of a tensor program."""
        fields = graph_fields(
            magnetic=magnetic, ranked=limit is not None, molecular=molecular
        )
        named = dict(zip(fields, args, strict=True))
        if limit is not None:
            named["selection"] = NeighborSelection(
                limit,
                preserve_holes=preserve_holes,
                **{name: named.pop(name) for name in SELECTION_FIELDS},
            )
        inputs = {name: named.pop(name) for name in cls._fields if name in named}
        graph = NeighborGraph(**named, destination_sorted=destination_sorted)
        return cls(graph, **inputs)

    @classmethod
    def from_graph(
        cls,
        graph: NeighborGraph,
        atype: torch.Tensor,
        *,
        n_local: torch.Tensor | None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
    ) -> "GraphInputs":
        """Bind ownership without changing a shared search result."""
        if n_local is not graph.n_local:
            graph = replace(graph, n_local=n_local)
        return cls(graph, atype, spin, fparam, aparam, charge_spin)

    @classmethod
    def from_batch(
        cls,
        model: torch.nn.Module,
        batch: BatchGraph,
        coord: torch.Tensor,
        *,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: torch.Tensor | None,
        spin: torch.Tensor | None,
    ) -> "GraphInputs":
        """Bind complete frames and align each atom field with the physical nodes."""
        counts = batch.graph.n_node
        fparam, charge_spin = frame_parameters(
            model, coord, counts.shape[0], fparam, charge_spin
        )
        size = coord.numel() // 3
        if aparam is not None:
            aparam = batch.nodes(aparam.reshape(size, model.get_dim_aparam()))
        if spin is not None:
            spin = batch.nodes(spin.reshape(size, 3))
        # Full-neighborhood programs bind an explicit owner count. A live
        # selected batch has no halo and needs no ownership gather.
        return cls.from_graph(
            batch.graph,
            batch.atype,
            n_local=counts if batch.graph.selection is None else None,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
        )

    def evaluate(
        self,
        model: torch.nn.Module,
        topologies: dict[str, "Topology"],
        probes: torch.Tensor | None = None,
        *,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        do_atomic_virial: bool = False,
        request: frozenset[str] | None = None,
        comm_dict: "dict[str, torch.Tensor] | RowExchange | None" = None,
        n_global: torch.Tensor | None = None,
        input_precision: torch.dtype | None = None,
        compute_virial: bool = True,
        fields: OutputRequest | None = None,
        sites: Callable | None = None,
        mat_draws: tuple[torch.Tensor | None, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the graph responses and expose the requested physical fields."""
        inputs = self
        if n_global is not None and n_global is not self.graph.n_global:
            inputs = self._replace(graph=replace(self.graph, n_global=n_global))
        result = evaluate_graph_outputs(
            model,
            inputs,
            topologies=topologies,
            hvp_probes=probes,
            hessian_layout=hessian_layout,
            do_atomic_virial=do_atomic_virial,
            request=request,
            comm_dict=comm_dict,
            compute_virial=compute_virial,
            fields=fields,
            sites_fn=sites,
            mat_draws=mat_draws,
        )
        definition = model.model_output_def()
        if input_precision is not None:
            for name, value in result.items():
                field = definition.get(name)
                if field is not None and field.is_reduced():
                    result[name] = value.to(energy_dtype(torch))
                elif value.is_floating_point():
                    result[name] = value.to(input_precision)
        if (
            model.has_spin()
            and model.site_offsets is None
            and (request is None or "mask_mag" in request)
        ):
            result["mask_mag"] = model.magnetic_mask(self.atype)
        return translate_output(
            definition,
            result,
            model_output_kind(model),
            do_atomic_virial=do_atomic_virial,
            request=request,
        )


def evaluate_graph(
    call: GraphCall,
    inputs: GraphInputs,
    topologies: dict[str, "Topology"],
    probes: torch.Tensor | None = None,
    *,
    hessian_layout: tuple[torch.Tensor, int] | None = None,
    input_precision: torch.dtype | None = None,
    executor: "ModelExecutor | None" = None,
    mat_draws: tuple[torch.Tensor | None, ...] | None = None,
) -> dict[str, torch.Tensor]:
    """Dispatch one bound request according to the actual batch layout."""
    model = call.model
    if executor is not None and executor.model is not model:
        raise ValueError("The executor belongs to a different model.")
    if (
        executor is not None
        # A trace with dynamic attention pairs cannot lower an indexed
        # read from an empty node axis, even if the index is empty.
        and inputs.atype.numel() > 0
    ):

        def run(
            directions: torch.Tensor | None,
            layout: tuple[torch.Tensor, int] | None,
        ) -> dict[str, torch.Tensor]:
            return executor.evaluate(
                call,
                inputs,
                topologies,
                directions,
                input_precision=input_precision,
                mat_draws=mat_draws,
                hessian_layout=layout,
            )

        if hessian_layout is None or not executor.uses_joint(
            inputs,
            topologies,
            probes,
            detach_topology_leaves=call.fields.spatial,
        ):
            return run(probes, hessian_layout)
        # A joint trace includes the parameter pullback. Batch directions
        # before tracing so one forward supplies every Cartesian projection.
        values = {}

        def project(block: torch.Tensor) -> torch.Tensor:
            values.update(run(block.movedim(0, -1), None))
            return values.pop("hvp")

        node_index, nloc = hessian_layout
        values["hessian"] = assemble_hessian(
            project,
            node_index,
            inputs.graph.n_node.shape[0],
            nloc,
            force_dtype(inputs.graph),
            create_graph=True,
            split=False,
        )
        return values

    return inputs.evaluate(
        model,
        topologies,
        probes,
        hessian_layout=hessian_layout,
        do_atomic_virial=call.fields.atom_virial,
        request=call.request,
        input_precision=input_precision,
        fields=call.fields,
        sites=call.sites,
        mat_draws=mat_draws,
    )


@contextmanager
def _derivative_mode(needs_derivatives: bool) -> Iterator[None]:
    """Leave inference mode only when the resolved request needs autograd."""
    if needs_derivatives and torch.is_inference_mode_enabled():
        # The lower enables gradients only around the physical response.
        with torch.inference_mode(False), torch.no_grad():
            yield
    else:
        yield


def _prepare_batch(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    spin: torch.Tensor | None,
    *,
    grid: torch.Tensor | None = None,
    method: str | None = None,
    neighbor_list: Any | None = None,
    prepared_batch: BatchGraph | None = None,
    displaced: bool = False,
    needs_derivatives: bool = False,
    geometry_dtype: torch.dtype | None = None,
) -> tuple[BatchGraph, GraphInputs, torch.Tensor, torch.Tensor | None, torch.dtype]:
    """Build a physical graph outside the trace and align its input fields."""
    if neighbor_list is not None and method is not None:
        raise ValueError("Specify a neighbor_list or a graph search method, not both.")
    if needs_derivatives:
        # Views of inference tensors cannot be saved for backward.
        if prepared_batch is not None and prepared_batch.graph.edge_vec.is_inference():
            prepared_batch = None
        coord, atype, box, n_node, fparam, aparam, charge_spin, spin, grid = (
            value.clone() if value is not None and value.is_inference() else value
            for value in (
                coord,
                atype,
                box,
                n_node,
                fparam,
                aparam,
                charge_spin,
                spin,
                grid,
            )
        )
    precision = coordinate_dtype(array_api_compat.array_namespace(coord), coord.dtype)
    dtype = geometry_dtype or interface_dtype(torch)
    coord = coord.to(dtype)
    if model.site_offsets is not None:
        if spin is None:
            raise ValueError(
                "Virtual sites require spin vectors for the physical atoms."
            )
        # Site construction promotes positions and offsets for the search.
        # Physical displacements and forces retain the bound coordinate dtype.
        spin = spin.to(torch.promote_types(spin.dtype, model.virtual_scale_mask.dtype))
    elif spin is not None:
        spin = spin.to(precision).to(dtype)

    def cast(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value.to(precision).to(dtype)

    local_box, fparam, aparam, charge_spin = map(
        cast, (box, fparam, aparam, charge_spin)
    )
    positions = coord.reshape(*atype.shape, 3)
    nframes = atype.shape[0] if n_node is None else n_node.shape[0]
    cells = local_box.reshape(nframes, 9) if local_box is not None else None
    batch = prepared_batch
    # A displaced frame can change the edge set. An outer potential needs
    # the selected geometry on its autograd tape.
    if batch is None or displaced or batch.requires_rebuild(positions, cells, grid):
        batch = build_batch_graph(
            model,
            method,
            positions,
            atype,
            cells,
            n_node,
            spin=spin,
            grid=grid,
            neighbor_list=neighbor_list,
        )
    else:
        batch = batch.for_evaluation()
    inputs = GraphInputs.from_batch(
        model,
        batch,
        positions,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        spin=spin,
    )
    cell = topology_cell(model.atomic_model, box, local_box)
    return batch, inputs, coord, cell, precision


def forward_graph(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    spin: torch.Tensor | None = None,
    n_node: torch.Tensor | None = None,
    *,
    grid: torch.Tensor | None = None,
    executor: "ModelExecutor | None" = None,
    request: frozenset[str] | None = None,
    probes: torch.Tensor | None = None,
    prepared_batch: BatchGraph | None = None,
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
    neighbor_list: Any | None = None,
    method: str | None = None,
) -> dict[str, torch.Tensor]:
    """Prepare compact geometry outside the trace and restore the input layout."""
    if model.has_spin() and spin is None:
        raise ValueError("Provide spin values for all physical atoms")
    if model.has_grid() and grid is None:
        raise ValueError("Grid density requires grid coordinates for each frame.")
    if grid is not None and neighbor_list is not None:
        raise ValueError("Grid queries do not accept an external neighbor_list.")
    if box is not None and has_periodic_topology(
        model.atomic_model.required_topologies()
    ):
        box = box.double()
        validate_cells(box, reciprocal=True)
    call = GraphCall.from_model(
        model,
        request=request,
        do_atomic_virial=do_atomic_virial,
        magnetic=spin is not None,
        second_derivatives=compute_hessian or probes is not None,
    )
    return evaluate_batch(
        call,
        coord,
        atype,
        box=box,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        spin=spin,
        n_node=n_node,
        grid=grid,
        executor=executor,
        probes=probes,
        prepared_batch=prepared_batch,
        compute_hessian=compute_hessian,
        neighbor_list=neighbor_list,
        method=method,
    )


def evaluate_batch(
    call: GraphCall,
    coord: torch.Tensor,
    atype: torch.Tensor,
    *,
    box: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    spin: torch.Tensor | None = None,
    n_node: torch.Tensor | None = None,
    grid: torch.Tensor | None = None,
    executor: "ModelExecutor | None" = None,
    probes: torch.Tensor | None = None,
    prepared_batch: BatchGraph | None = None,
    geometries: list[BatchGraph] | None = None,
    displaced: bool = False,
    compute_hessian: bool = False,
    geometry_dtype: torch.dtype | None = None,
    method: str | None = None,
    neighbor_list: Any | None = None,
    mat_draws: tuple[torch.Tensor | None, ...] | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate a selected graph call on a padded or packed batch."""
    model, request = call.model, call.request
    do_atomic_virial = call.fields.atom_virial
    if compute_hessian and probes is not None:
        raise ValueError("Choose a full Hessian or projected Hessian products.")
    if compute_hessian and n_node is not None:
        raise ValueError(_HESSIAN_AXIS_ERROR)
    nframes = atype.shape[0] if n_node is None else n_node.shape[0]
    nloc = atype.shape[1] if n_node is None else 0
    _check_atom_conditions(model.atomic_model, atype, aparam, spin)
    fparam = bind_frame_parameters(model.atomic_model, nframes, fparam)
    # Resolve folded states and table indices before any working-precision cast.
    charge_spin = bind_model_charge_spin(model.atomic_model, nframes, charge_spin)
    if probes is not None and (
        probes.ndim < 2
        or probes.shape[-1] <= 0
        or probes.shape[:-1] not in ((*atype.shape, 3), (atype.numel(), 3))
    ):
        raise ValueError(
            f"Expected probes with shape {(*atype.shape, 3, 'K')}, got {probes.shape}."
        )
    coord, box, grid = grid_input_coordinates(coord, box, grid, aparam)
    if not model_uses_bounded_neighbors(model):
        coord = coord.detach()
        box = box.detach() if box is not None else None
    fields = call.fields
    with _derivative_mode(fields.needs_derivatives):
        batch, inputs, coord, cell, input_precision = _prepare_batch(
            model,
            coord,
            atype,
            box,
            n_node,
            fparam,
            aparam,
            charge_spin,
            spin,
            grid=grid,
            prepared_batch=prepared_batch,
            displaced=displaced,
            needs_derivatives=fields.needs_derivatives,
            geometry_dtype=geometry_dtype,
            method=method,
            neighbor_list=neighbor_list,
        )
        if not displaced and call.observe is not None:
            call.observe(batch.graph, batch.atype)
        if geometries is not None:
            # Participation follows the actual selected edges, including those
            # entering or leaving the cutoff at displaced probe coordinates.
            geometries.append(batch)
        graph, types, node_index = inputs.graph, inputs.atype, batch.node_index
        # An empty public request still carries the validity of physical nodes.
        if call.mask_only:
            _, _, live = model.atomic_model._prepare_graph_nodes(
                graph.n_node, graph.n_local, types, graph.edge_vec
            )
            result = {"mask": live.int()}
            output_fields = model.translated_output_def() if grid is not None else {}
            return batch.restore(
                result, output_fields, nloc, extra_nodes=("mask",), grid=grid
            )
        if probes is not None:
            if probes.is_inference():
                probes = probes.clone()
            probes = batch.nodes(probes.reshape(atype.numel(), 3, probes.shape[-1]))

        topologies = batch.topologies(model.atomic_model, coord, cell)
        if compute_hessian and (node_index is None or not node_index.numel()):
            # Reducing the empty atomic energy preserves the zero parameter pullback.
            needs_energy = request is not None and "atom_energy" not in request
            empty_request = request | {"atom_energy"} if needs_energy else request
            result = inputs.evaluate(
                model,
                topologies,
                request=empty_request,
                fields=fields._replace(atomic=True, second=False),
                sites=call.sites,
                do_atomic_virial=do_atomic_virial,
                input_precision=input_precision,
                mat_draws=mat_draws,
            )
            zero = result["atom_energy"].sum().to(input_precision)
            energy_shape = model.atomic_output_def()["energy"].shape
            components = () if energy_shape == [1] else tuple(energy_shape)
            result["hessian"] = zero.expand(nframes, *components, 3 * nloc, 3 * nloc)
            if needs_energy:
                del result["atom_energy"]
        else:
            result = evaluate_graph(
                call,
                inputs,
                topologies,
                probes,
                executor=executor,
                hessian_layout=(node_index, nloc) if compute_hessian else None,
                input_precision=input_precision,
                mat_draws=mat_draws,
            )
        output_fields = model.translated_output_def() if node_index is not None else {}
        extra_nodes = ("hvp",) if probes is not None else ()
        return batch.restore(
            result, output_fields, nloc, extra_nodes=extra_nodes, grid=grid
        )


def evaluate_frames(
    plan: GraphPlan,
    frames: "AtomicFrames",
    *,
    computation: "Computation",
    method: str | None,
    executor: "ModelExecutor | None",
    prepared: BatchGraph | None,
    geometries: list[BatchGraph] | None,
    rows: torch.Tensor | None,
    directions: torch.Tensor | None,
    displaced: tuple[torch.Tensor, torch.Tensor] | None,
    step: float | None,
    mat_draws: tuple[torch.Tensor | None, ...] | None,
) -> "DirectValues":
    """Run an already selected graph program on the original frame and atom axes."""
    from deepmd.dpmodel.composition.evaluation.computation import (
        DirectValues,
    )

    positions, types = frames.positions, frames.atom_types
    counts = None if frames.slot_offsets is None else frames.slot_offsets.diff()
    conditions = {
        name: value.values
        for name, value in frames.conditions.items()
        if value is not None
    }
    full = plan.center.fields.second and "hessian" in plan.center.request
    probes = None
    if directions is not None and displaced is None:
        probes = expand_directions(directions, rows, positions).movedim(0, -1)

    def submit(
        call: GraphCall,
        coord: torch.Tensor,
        records: list[BatchGraph] | None,
        *,
        center: bool,
    ) -> dict[str, torch.Tensor]:
        return evaluate_batch(
            call,
            coord,
            types,
            box=frames.cell if frames.pbc else None,
            n_node=counts,
            method=method,
            executor=executor,
            prepared_batch=prepared if center else None,
            displaced=not center,
            geometries=records,
            geometry_dtype=coord.dtype,
            compute_hessian=full and center,
            probes=None if full else probes,
            mat_draws=mat_draws,
            **conditions,
        )

    output = {}
    if (
        not plan.center.mask_only
        or plan.center.observe is not None
        or geometries is not None
    ):
        output = submit(plan.center, positions, geometries, center=True)
    if displaced is not None:

        def force_at(coord: torch.Tensor, sides: list[BatchGraph]) -> torch.Tensor:
            side = submit(plan.displaced, coord, sides, center=False)
            return side["force"].reshape(-1, 3)[rows]

        output["hvp"] = force_difference(
            force_at, displaced, directions, step, computation, frames, geometries
        )
    elif probes is not None:
        if full:
            # A complete matrix already contains all force pullbacks. Its
            # first axis indexes the projected force components.
            output["hvp"] = output["hessian"].mT @ probes.flatten(1, 2)
        output["hvp"] = output["hvp"].reshape(-1, 3, probes.shape[-1])[rows]
    if full:
        output["hessian"] = physical_hessians(output["hessian"], types, rows)

    values = DirectValues()
    real = types >= 0
    mask = output["mask"].bool() if "mask" in output else real
    for name in plan.request:
        spec = plan.model.output_specs[name]
        response = plan.model.responses.get(name)
        if response is None:
            data = output[name]
            if spec.row_axis is not None:
                values.output_validity[name] = mask
                if spec.axes in (("atom",), ("point",)):
                    data = data.reshape(mask.shape)
            else:
                values.output_contributions[name] = mask
                if not spec.axes:
                    data = data.reshape(frames.nframes)
                if plan.model.get_intensive():
                    if counts is None:
                        valid = mask.any(dim=1)
                    else:
                        prefix = torch.cat((counts.new_zeros(1), mask.cumsum(0)))
                        valid = prefix[frames.slot_offsets].diff() > 0
                    values.output_validity[name] = valid
        else:
            kind = response.kind
            data = output[kind]
            if kind in ("force", "atom_virial"):
                values.output_validity[name] = real
                # The graph restores node-major rows, whereas a tensor
                # response lists its source components before the atom axis.
                if spec.row_axis:
                    data = data.movedim(types.ndim - 1, types.ndim - 1 + spec.row_axis)
            elif kind == "force_mag":
                values.output_validity[name] = (
                    output["mask_mag"].reshape_as(real).bool()
                )
            if kind in ("virial", "atom_virial"):
                data = data.unflatten(-1, (3, 3))
        values.outputs[name] = data
    return values
