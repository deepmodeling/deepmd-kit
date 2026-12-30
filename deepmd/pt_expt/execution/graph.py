# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometry, conditions and requested outputs for graph models."""

from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.model.base_model import (
    graph_model,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.make_model import (
    grid_input_coordinates,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name_mag,
)
from deepmd.pt_expt.kernels.utils import (
    fused_operators_enabled,
)
from deepmd.pt_expt.model.batch_graph import (
    BatchGraph,
    build_batch_graph,
    forward_batch_graph,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.execution.model import (
        ModelExecutor,
    )
    from deepmd.pt_expt.neighbor.canonical_graph import (
        BorderPlan,
    )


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

    if hasattr(model, "get_dim_fparam") and (dim := model.get_dim_fparam()) > 0:
        fparam = broadcast(
            fparam if fparam is not None else model.get_default_fparam(), dim
        )
    if (dim := model.get_dim_chg_spin()) > 0:
        charge_spin = broadcast(
            charge_spin if charge_spin is not None else model.get_default_chg_spin(),
            dim,
        )
    return fparam, charge_spin


class GraphInputs(NamedTuple):
    """Flat input order shared by the graph trace and each real batch."""

    atype: torch.Tensor
    n_node: torch.Tensor
    n_local: torch.Tensor | None
    edge_index: torch.Tensor
    edge_vec: torch.Tensor
    edge_mask: torch.Tensor
    destination_order: torch.Tensor | None
    destination_row_ptr: torch.Tensor | None
    source_order: torch.Tensor | None
    source_row_ptr: torch.Tensor | None
    spin: torch.Tensor | None = None
    fparam: torch.Tensor | None = None
    aparam: torch.Tensor | None = None
    charge_spin: torch.Tensor | None = None
    selection: NeighborSelection | None = None
    coord: torch.Tensor | None = None
    token_mask: torch.Tensor | None = None

    @classmethod
    def program_fields(
        cls, *, magnetic: bool, ranked: bool = False, molecular: bool = False
    ) -> tuple[str, ...]:
        """Bind the tensor axes in the same order for tracing and execution."""
        fields = cls._fields[: cls._fields.index("selection")]
        if not magnetic:
            fields = tuple(name for name in fields if name != "spin")
        if ranked:
            fields += ("centers", "displacements", "sources")
        if molecular:
            fields += ("coord", "token_mask")
        return fields

    def tensor_args(self, *, magnetic: bool = True) -> tuple[torch.Tensor | None, ...]:
        """Exclude the static selection limit from the dynamic tensor arguments."""
        args = self[: self._fields.index("selection")]
        if not magnetic:
            i = self._fields.index("spin")
            args = args[:i] + args[i + 1 :]
        if self.selection is not None:
            args += (
                self.selection.centers,
                self.selection.displacements,
                self.selection.sources,
            )
        if self.coord is not None:
            args += (self.coord, self.token_mask)
        return args

    @classmethod
    def from_tensor_args(
        cls,
        args: tuple[torch.Tensor | None, ...],
        *,
        magnetic: bool = True,
        limit: int | None = None,
        molecular: bool = False,
        preserve_holes: bool = False,
    ) -> "GraphInputs":
        """Reconstruct the graph with the model's static neighbor policy."""
        fields = cls.program_fields(
            magnetic=magnetic, ranked=limit is not None, molecular=molecular
        )
        named = dict(zip(fields, args, strict=True))
        if limit is not None:
            named["selection"] = NeighborSelection(
                limit,
                named.pop("centers"),
                named.pop("displacements"),
                preserve_holes=preserve_holes,
                sources=named.pop("sources"),
            )
        return cls(**named)

    @staticmethod
    def geometry(
        graph: NeighborGraph, atype: torch.Tensor, n_local: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        """Bind the ordinary graph prefix for live and deployed programs."""
        return (
            atype,
            graph.n_node,
            n_local,
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            graph.destination_order,
            graph.destination_row_ptr,
            graph.source_order,
            graph.source_row_ptr,
        )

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
        """Bind the geometry, ownership and optional conditions of a flat batch."""
        return cls(
            *cls.geometry(graph, atype, n_local),
            coord=graph.coord,
            token_mask=graph.token_mask,
            selection=graph.selection,
            spin=spin,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
        )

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
        topologies: dict[str, Any],
        probes: torch.Tensor | None = None,
        *,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        do_atomic_virial: bool = False,
        destination_sorted: bool = False,
        request: frozenset[str] | None = None,
        comm_dict: "dict[str, torch.Tensor] | BorderPlan | None" = None,
        n_global: torch.Tensor | None = None,
        input_precision: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the physical graph and return the requested public fields."""
        model = graph_model(model)
        result = model.forward_common_lower_graph(
            **self._asdict(),
            destination_sorted=destination_sorted,
            topologies=topologies,
            hvp_probes=probes,
            hessian_layout=hessian_layout,
            do_atomic_virial=do_atomic_virial,
            request=request,
            comm_dict=comm_dict,
            n_global=n_global,
        )
        if input_precision is not None:
            result = model._output_type_cast(result, input_precision)
        out = model._translate_eager_call(
            result,
            self.atype,
            do_atomic_virial=do_atomic_virial,
            request=request,
        )
        if probes is not None:
            out["hvp"] = result["hvp"]
        return out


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
    displaced: bool = False,
    with_csr: bool = False,
) -> tuple[BatchGraph, GraphInputs, dict[str, Any]]:
    """Build a physical graph outside the trace and align its input fields."""
    if neighbor_list is not None and method is not None:
        raise ValueError("Specify a neighbor_list or a graph search method, not both.")
    if method is None:
        method = getattr(model, "neighbor_graph_method", None)
    if method is None:
        bounded = neighbor_list is not None or model_uses_bounded_neighbors(model)
        method = "auto" if bounded else "dense"
    positions = coord.reshape(*atype.shape, 3)
    nframes = atype.shape[0] if n_node is None else n_node.shape[0]
    cells = box.reshape(nframes, 9) if box is not None else None
    # Only the measured geometry updates contact statistics. A displaced
    # frame needs its own neighbors, including pairs crossing the cutoff.
    build = build_batch_graph if displaced else forward_batch_graph
    batch = build(
        model,
        method,
        positions,
        atype,
        cells,
        n_node,
        spin=spin,
        grid=grid,
        neighbor_list=neighbor_list,
        with_csr=with_csr,
    )
    inputs = GraphInputs.from_batch(
        model,
        batch,
        positions,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        spin=spin,
    )
    topologies = batch.topologies(model.atomic_model, positions, cells)
    return batch, inputs, topologies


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
        field.r_hessian for field in definition.get_data().values()
    )
    if hessian and n_node is not None:
        raise NotImplementedError("Hessian outputs require a rectangular atom axis.")
    coord, box, grid = grid_input_coordinates(coord, box, grid, aparam)
    coord, box, fparam, aparam, charge_spin, spin, precision = model._input_type_cast(
        coord, box, fparam, aparam, charge_spin, spin
    )

    # Graph storage is local to evaluation. Only the restored fields need
    # to survive until the public output precision is applied.
    def evaluate() -> dict[str, torch.Tensor]:
        batch, inputs, topologies = _prepare_batch(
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
            method=neighbor_graph_method,
            neighbor_list=neighbor_list,
            with_csr=not model.training
            and not hessian
            and fused_operators_enabled()
            and model.atomic_model.uses_fused_csr(),
        )
        width = atype.shape[1] if n_node is None else 0
        result = model.forward_common_lower_graph(
            **inputs._asdict(),
            request=request,
            destination_sorted=batch.graph.destination_sorted,
            do_atomic_virial=do_atomic_virial,
            topologies=topologies,
            hessian_layout=(batch.node_index, width) if hessian else None,
        )
        # A bare backbone can receive spin before a head declares magnetic fields.
        extra = ()
        if spin is not None and not model.has_spin():
            extra = tuple(
                get_deriv_name_mag(key)[0]
                for key, field in definition.get_data().items()
                if field.r_differentiable
            )
        fields = model.model_output_def().get_data() if n_node is None else {}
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
    displaced: bool = False,
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
) -> dict[str, torch.Tensor]:
    """Prepare compact geometry outside the trace and restore the input layout."""
    model = graph_model(model)
    if compute_hessian and n_node is not None:
        raise ValueError("A full Hessian requires a rectangular atom axis")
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
    batch, inputs, topologies = _prepare_batch(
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
        displaced=displaced,
    )
    graph, types, node_index = batch
    # An empty public request still carries the validity of physical nodes.
    if (
        request is not None
        and request.issubset({"mask"})
        and spin is None
        and probes is None
        and not compute_hessian
    ):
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
        if executor is None or (not model.training and not executor.compile_eval):
            return inputs.evaluate(
                model,
                topologies,
                probes,
                request=fields,
                hessian_layout=layout,
                do_atomic_virial=do_atomic_virial,
                destination_sorted=graph.destination_sorted,
                input_precision=input_precision,
            )
        return executor.compiled_graph_lower(
            graph,
            inputs,
            topologies,
            probes,
            input_precision=input_precision,
            request=fields,
            hessian_layout=layout,
            do_atomic_virial=do_atomic_virial,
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
