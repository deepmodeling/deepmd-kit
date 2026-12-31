# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometry, conditions and requested outputs for graph models."""

from collections.abc import (
    Iterator,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.atomic_model.geometry import (
    grid_input_coordinates,
    topology_cell,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name_mag,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
    build_batch_graph,
)
from deepmd.execution.programs.training import (
    TrainingCall,
    TrainingPlan,
    can_use_graph_mask,
    finite_difference_requests,
    resolve_training_engine,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.geometry.communication import (
        RowExchange,
    )
    from deepmd.execution.programs.executor import (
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
        rows = torch.as_tensor(value, dtype=coord.dtype, device=coord.device)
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


# Only compiled and exported programs require a positional tensor signature.
_GEOMETRY = (
    "n_node",
    "n_local",
    "edge_index",
    "edge_vec",
    "edge_mask",
    "destination_order",
    "destination_row_ptr",
    "source_order",
    "source_row_ptr",
)
_CONDITIONS = ("fparam", "aparam", "charge_spin")
_SELECTION = ("centers", "displacements", "sources")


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

    @staticmethod
    def program_fields(
        *, magnetic: bool, ranked: bool = False, molecular: bool = False
    ) -> tuple[str, ...]:
        """Name the arguments in the tensor order of a compiled program."""
        fields = ("atype", *_GEOMETRY)
        if magnetic:
            fields += ("spin",)
        fields += _CONDITIONS
        if ranked:
            fields += _SELECTION
        if molecular:
            fields += ("coord", "token_mask")
        return fields

    def named_tensors(
        self, *, magnetic: bool = True
    ) -> Iterator[tuple[str, torch.Tensor | None]]:
        """Read each program slot from its owner, including absent conditions."""
        graph = self.graph
        fields = self.program_fields(
            magnetic=magnetic,
            ranked=graph.selection is not None,
            molecular=graph.coord is not None,
        )
        for name in fields:
            if name in self._fields:
                yield name, getattr(self, name)
            elif name in _SELECTION:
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
        fields = cls.program_fields(
            magnetic=magnetic, ranked=limit is not None, molecular=molecular
        )
        named = dict(zip(fields, args, strict=True))
        if limit is not None:
            named["selection"] = NeighborSelection(
                limit,
                preserve_holes=preserve_holes,
                **{name: named.pop(name) for name in _SELECTION},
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
        executor: "ModelExecutor | None" = None,
        internal: bool = False,
        compute_virial: bool = True,
        training_call: TrainingCall | None = None,
    ) -> dict[str, torch.Tensor]:
        """Select an implementation before applying the public output contract.

        The model's internal API restores its own fields before translating
        them. Compiled programs expose the selected public fields directly.
        """
        if executor is not None and executor.model is not model:
            raise ValueError("The executor belongs to a different model.")
        graph = self.graph
        if n_global is None:
            n_global = graph.n_global
        second = probes is not None or hessian_layout is not None
        route = None
        if model.training and n_global is None and comm_dict is None:
            if training_call is not None:
                route = training_call.engine
            else:
                route = resolve_training_engine(
                    model,
                    device=graph.edge_vec.device,
                    request=request,
                    compute_virial=compute_virial,
                    do_atomic_virial=do_atomic_virial,
                    second_derivatives=second,
                )
        if (
            route is not None
            and route.task.model is model
            and route.task.device == graph.edge_vec.device
            and route.task.keys == request
            and route.task.compute_virial == compute_virial
            and route.task.do_atomic_virial == do_atomic_virial
            and route.task.fields.second == second
            and route.accepts(
                self, topologies, probes=probes, hessian_layout=hessian_layout
            )
        ):
            result = route.evaluate(
                self,
                topologies,
                probes=probes,
                hessian_layout=hessian_layout,
                compiler=executor.region(route.scope) if executor is not None else None,
            )
        elif (
            executor is not None
            and (model.training or executor.compile_eval)
            and not internal
            and comm_dict is None
            and compute_virial
        ):
            return executor.compiled_graph_lower(
                self,
                topologies,
                probes,
                input_precision=input_precision,
                request=request,
                hessian_layout=hessian_layout,
                do_atomic_virial=do_atomic_virial,
                n_global=n_global,
            )
        else:
            inputs = self
            if n_global is not graph.n_global:
                inputs = self._replace(graph=replace(graph, n_global=n_global))
            result = model.forward_common_lower_graph(
                inputs,
                topologies=topologies,
                hvp_probes=probes,
                hessian_layout=hessian_layout,
                do_atomic_virial=do_atomic_virial,
                request=request,
                comm_dict=comm_dict,
                compute_virial=compute_virial,
            )
        if internal:
            return result
        if input_precision is not None:
            result = model._output_type_cast(result, input_precision)
        return model._translate_eager_call(
            result,
            self.atype,
            do_atomic_virial=do_atomic_virial,
            request=request,
        )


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
) -> tuple[BatchGraph, GraphInputs]:
    """Build a physical graph outside the trace and align its input fields."""
    if neighbor_list is not None and method is not None:
        raise ValueError("Specify a neighbor_list or a graph search method, not both.")
    positions = coord.reshape(*atype.shape, 3)
    nframes = atype.shape[0] if n_node is None else n_node.shape[0]
    cells = box.reshape(nframes, 9) if box is not None else None
    batch = prepared_batch
    # A displaced frame can change the edge set. An outer potential needs
    # the selected geometry on its autograd tape.
    if batch is None or displaced or batch.requires_rebuild(positions, cells, grid):
        if method is None:
            method = getattr(model, "neighbor_graph_method", None)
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
    if not displaced:
        model.observe_contacts(batch.graph, batch.atype)
    inputs = GraphInputs.from_batch(
        model,
        batch,
        positions,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        spin=spin,
    )
    return batch, inputs


def internal_graph_output(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    *,
    n_node: torch.Tensor | None = None,
    grid: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    spin: torch.Tensor | None = None,
    do_atomic_virial: bool = False,
    neighbor_list: Any | None = None,
    neighbor_graph_method: str | None = None,
    request: frozenset[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Return model fields before the head translates public names and shapes."""
    definition = model.atomic_output_def()
    hessian = (request is None or "hessian" in request) and any(
        field.r_hessian for field in definition.values()
    )
    if hessian and n_node is not None:
        raise NotImplementedError(_HESSIAN_AXIS_ERROR)
    coord, box, grid = grid_input_coordinates(coord, box, grid, aparam)
    coord, local_box, fparam, aparam, charge_spin, spin, precision = (
        model._input_type_cast(coord, box, fparam, aparam, charge_spin, spin)
    )

    # Graph storage is local to evaluation. Only the restored fields need
    # to survive until the public output precision is applied.
    def evaluate() -> dict[str, torch.Tensor]:
        batch, inputs = _prepare_batch(
            model,
            coord,
            atype,
            local_box,
            n_node,
            fparam,
            aparam,
            charge_spin,
            spin,
            grid=grid,
            method=neighbor_graph_method,
            neighbor_list=neighbor_list,
        )
        width = atype.shape[1] if n_node is None else 0
        cell = topology_cell(model.atomic_model, box, local_box)
        result = inputs.evaluate(
            model,
            batch.topologies(model.atomic_model, coord, cell),
            internal=True,
            request=request,
            do_atomic_virial=do_atomic_virial,
            hessian_layout=(batch.node_index, width) if hessian else None,
        )
        # A bare backbone can receive spin before a head declares magnetic fields.
        extra = ()
        if spin is not None and not model.has_spin():
            extra = tuple(
                get_deriv_name_mag(key)
                for key, field in definition.items()
                if field.r_differentiable
            )
        fields = model.model_output_def() if n_node is None else {}
        return batch.restore(result, fields, width, extra_nodes=extra, grid=grid)

    return model._output_type_cast(evaluate(), precision)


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
    training_plan: TrainingPlan | None = None,
    prepared_batch: BatchGraph | None = None,
    displaced: bool = False,
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
) -> dict[str, torch.Tensor]:
    """Prepare compact geometry outside the trace and restore the input layout."""
    if training_plan is not None and training_plan.model is not model:
        raise ValueError("The training plan belongs to a different model.")
    if compute_hessian and probes is not None:
        raise ValueError("Choose a full Hessian or projected Hessian products.")
    if compute_hessian and n_node is not None:
        raise ValueError(_HESSIAN_AXIS_ERROR)
    nframes = atype.shape[0] if n_node is None else n_node.shape[0]
    nloc = atype.shape[1] if n_node is None else 0
    coord, box, grid = grid_input_coordinates(coord, box, grid, aparam)
    input_precision = None
    if model_uses_bounded_neighbors(model):
        coord, box, fparam, aparam, charge_spin, spin, input_precision = (
            model._input_type_cast(coord, box, fparam, aparam, charge_spin, spin)
        )
    else:
        coord = coord.detach()
        box = box.detach() if box is not None else None
    batch, inputs = _prepare_batch(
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
    )
    graph, types, node_index = inputs.graph, inputs.atype, batch.node_index
    # An empty public request still carries the validity of physical nodes.
    call = None
    if training_plan is not None:
        call = training_plan.displaced if displaced else training_plan.center
    mask_only = (
        call.mask_only
        if call is not None and call.request == request
        else can_use_graph_mask(request, magnetic=spin is not None or model.has_spin())
    )
    if mask_only and probes is None and not compute_hessian:
        _, live = model.atomic_model._prepare_graph_nodes(
            graph.n_node, graph.n_local, types, graph.edge_vec
        )
        result = {"mask": live.int()}
        if input_precision is not None:
            result = model._output_type_cast(result, input_precision)
        fields = model.translated_output_def() if grid is not None else {}
        return batch.restore(result, fields, nloc, extra_nodes=("mask",), grid=grid)
    if probes is not None:
        probes = batch.nodes(probes.reshape(atype.numel(), 3, probes.shape[-1]))

    def evaluate(
        layout: tuple[torch.Tensor, int] | None,
        fields: frozenset[str] | None,
    ) -> dict[str, torch.Tensor]:
        return inputs.evaluate(
            model,
            batch.topologies(model.atomic_model, coord, box),
            probes,
            executor=executor,
            training_call=call,
            request=fields,
            hessian_layout=layout,
            do_atomic_virial=do_atomic_virial,
            input_precision=input_precision,
        )

    if not compute_hessian:
        result = evaluate(None, request)
    elif node_index is not None and node_index.numel():
        result = evaluate((node_index, nloc), request)
    else:
        # Reducing the empty atomic energy preserves the zero parameter pullback.
        needs_energy = request is not None and "atom_energy" not in request
        result = evaluate(None, request | {"atom_energy"} if needs_energy else request)
        result["hessian"] = (
            result["atom_energy"].sum().expand(nframes, 3 * nloc, 3 * nloc)
        )
        if needs_energy:
            del result["atom_energy"]
    fields = model.translated_output_def() if node_index is not None else {}
    extra_nodes = ("hvp",) if probes is not None else ()
    return batch.restore(result, fields, nloc, extra_nodes=extra_nodes, grid=grid)


def finite_difference_hvp(
    model: torch.nn.Module,
    coord: torch.Tensor,
    *,
    probes: torch.Tensor,
    displacement: float,
    request: frozenset[str] | None = None,
    training_plan: TrainingPlan | None = None,
    **inputs: Any,
) -> dict[str, torch.Tensor]:
    """Project the force response using centered Cartesian displacements.

    Each column of ``probes`` has the shape of the input coordinates.
    Only the measured geometry can use prefetched neighbors and update
    contact statistics. Each perturbed geometry requires its own neighbors
    and long-range inputs, with the parameter pullback retained for both.
    """
    if training_plan is None:
        center, force = finite_difference_requests(request)
    else:
        if training_plan.displaced is None or training_plan.request != request:
            raise ValueError(
                "The training plan does not match the finite-difference objective."
            )
        center, force = training_plan.center.request, training_plan.displaced.request
        inputs["training_plan"] = training_plan
    result = forward_graph(model, coord, request=center, **inputs)
    products = []
    for direction in probes.unbind(-1):
        delta = displacement * direction.reshape_as(coord)
        minus = forward_graph(
            model, coord - delta, displaced=True, request=force, **inputs
        )["force"]
        plus = forward_graph(
            model, coord + delta, displaced=True, request=force, **inputs
        )["force"]
        products.append((minus - plus) / (2 * displacement))
    result["hvp"] = torch.stack(products, dim=-1)
    return result
