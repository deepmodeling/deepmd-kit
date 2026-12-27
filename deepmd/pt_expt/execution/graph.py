# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical inputs and predictions for live graph and neighbor-list models."""

from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.output_def import (
    EXTENDED_OUTPUT_NAMES,
)
from deepmd.pt_expt.model.batch_graph import (
    BatchGraph,
    build_batch_graph,
    forward_batch_graph,
)
from deepmd.pt_expt.model.graph_lower import (
    model_uses_graph_lower,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.execution.model import (
        ModelExecutor,
    )
    from deepmd.pt_expt.neighbor.canonical_graph import (
        BorderPlan,
    )


_LOCAL_OUTPUT_NAMES = {v: k for k, v in EXTENDED_OUTPUT_NAMES.items()}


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
    n_local: torch.Tensor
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

    @classmethod
    def program_fields(cls, *, magnetic: bool) -> tuple[str, ...]:
        """Ordinary programs omit only the spin slot of nonmagnetic models."""
        if magnetic:
            return cls._fields
        return tuple(name for name in cls._fields if name != "spin")

    @staticmethod
    def geometry(
        graph: NeighborGraph, atype: torch.Tensor, n_local: torch.Tensor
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
        n_local: torch.Tensor,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
    ) -> "GraphInputs":
        """Bind the geometry, ownership and optional conditions of a flat batch."""
        return cls(
            *cls.geometry(graph, atype, n_local),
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
            spin = batch.nodes(spin.detach().reshape(size, 3))
        return cls.from_graph(
            batch.graph,
            batch.atype,
            n_local=counts,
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
    ) -> dict[str, torch.Tensor]:
        """Evaluate the physical graph and return the requested public fields."""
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
        out = model._translate_eager_call(
            result,
            self.atype,
            do_atomic_virial=do_atomic_virial,
            request=request,
        )
        if probes is not None:
            out["hvp"] = result["hvp"]
        return out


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
    executor: "ModelExecutor | None" = None,
    request: frozenset[str] | None = None,
    probes: torch.Tensor | None = None,
    displaced: bool = False,
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
) -> dict[str, torch.Tensor]:
    """Prepare compact geometry outside the trace and restore the input layout."""
    if compute_hessian and n_node is not None:
        raise ValueError("A full Hessian requires a rectangular atom axis")
    nframes = atype.shape[0] if n_node is None else n_node.shape[0]
    nloc = atype.shape[1] if n_node is None else 0
    positions = coord.detach().reshape(*atype.shape, 3)
    cells = box.detach().reshape(nframes, 9) if box is not None else None
    method = getattr(model, "neighbor_graph_method", "dense")
    # Only the measured geometry updates contact statistics. A displaced
    # frame needs its own neighbors, including pairs crossing the cutoff.
    build = build_batch_graph if displaced else forward_batch_graph
    batch = build(model, method, positions, atype, cells, n_node)
    graph, types, node_index = batch
    # An empty public request still carries the validity of physical nodes.
    if request is not None and not request and probes is None and not compute_hessian:
        _, live = model.atomic_model._prepare_graph_nodes(
            graph.n_node, graph.n_local, types, graph.edge_vec
        )
        return batch.restore({"mask": live.int()}, {}, nloc, extra_nodes=("mask",))
    if probes is not None:
        probes = batch.nodes(probes.reshape(atype.numel(), 3, probes.shape[-1]))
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

    def evaluate(
        layout: tuple[torch.Tensor, int] | None,
        fields: frozenset[str] | None,
    ) -> dict[str, torch.Tensor]:
        if executor is None:
            return inputs.evaluate(
                model,
                topologies,
                probes,
                request=fields,
                hessian_layout=layout,
                do_atomic_virial=do_atomic_virial,
                destination_sorted=graph.destination_sorted,
            )
        return executor.compiled_graph_lower(
            graph,
            inputs,
            topologies,
            probes,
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
    return batch.restore(result, fields, nloc, extra_nodes=extra_nodes)


def evaluate_nlist(
    model: torch.nn.Module,
    extended_coord: torch.Tensor,
    extended_atype: torch.Tensor,
    nlist: torch.Tensor,
    mapping: torch.Tensor,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    *,
    ext_spin: torch.Tensor | None = None,
    hessian_width: int | None = None,
    request: frozenset[str] | None = None,
    do_atomic_virial: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluate an extended neighbor list with fixed periodic image ownership."""
    moments = () if ext_spin is None else (ext_spin,)
    # A full Hessian needs the extended force even for a force-free objective.
    needs_force = (
        hessian_width is not None and request is not None and "force" not in request
    )
    result = model.forward_lower(
        extended_coord,
        extended_atype,
        *moments,
        nlist,
        mapping,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        do_atomic_virial=do_atomic_virial,
        request=request | {"force"} if needs_force else request,
    )
    if hessian_width is not None:
        from deepmd.pt_expt.model.edge_transform_output import (
            cartesian_hessian,
        )

        result["hessian"] = cartesian_hessian(
            result["extended_force"],
            extended_coord,
            mapping=mapping,
            nloc=hessian_width,
            create_graph=model.training,
        )
        if needs_force:
            del result["extended_force"]
    return result


def fold_extended_outputs(
    result: dict[str, torch.Tensor], mapping: torch.Tensor, nloc: int
) -> dict[str, torch.Tensor]:
    """Add periodic image derivatives to their owners and keep local masks."""
    out: dict[str, torch.Tensor] = {}
    for key, value in result.items():
        name = _LOCAL_OUTPUT_NAMES.get(key)
        if name is None:
            out[key] = value
        elif name == "mask_mag":
            out[name] = value[:, :nloc]
        else:
            shape = value.shape[2:]
            index = mapping.reshape(*mapping.shape, *([1] * len(shape)))
            local = value.new_zeros((mapping.shape[0], nloc, *shape))
            out[name] = local.scatter_add(1, index.expand_as(value), value)
    return out


def forward_hessian(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    spin: torch.Tensor | None = None,
    *,
    executor: "ModelExecutor | None" = None,
    request: frozenset[str] | None = None,
    do_atomic_virial: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluate a rectangular energy batch with its full Cartesian Hessian."""
    if model_uses_graph_lower(model):
        return forward_graph(
            model,
            coord,
            atype,
            box,
            fparam,
            aparam,
            charge_spin,
            spin,
            executor=executor,
            request=request,
            compute_hessian=True,
            do_atomic_virial=do_atomic_virial,
        )
    from deepmd.pt_expt.model.edge_transform_output import (
        cartesian_hessian,
    )

    moments = {} if spin is None else {"spin": spin.detach()}
    coord = coord.detach().requires_grad_(True)
    if executor is not None and (model.training or executor.compile_eval):
        return executor(
            coord,
            atype,
            box=box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            compute_hessian=True,
            request=request,
            **moments,
        )
    needs_force = request is not None and "force" not in request
    result = model(
        coord,
        atype,
        box=box,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        do_atomic_virial=do_atomic_virial,
        request=request | {"force"} if needs_force else request,
        **moments,
    )
    result["hessian"] = cartesian_hessian(
        result["force"], coord, create_graph=model.training
    )
    if needs_force:
        del result["force"]
    return result
