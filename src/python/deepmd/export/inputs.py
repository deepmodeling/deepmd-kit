# SPDX-License-Identifier: LGPL-3.0-or-later
"""Example tensors and symbolic axes for each deployment signature."""

from __future__ import (
    annotations,
)

import dataclasses
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    unflatten_topologies,
)
from deepmd.execution.contract import (
    CUDAFreezeProfile,
)
from deepmd.execution.programs.layout import (
    CanonicalInputs,
    graph_tail,
)
from deepmd.execution.programs.samples import (
    build_graph_sample,
    synthetic_border_plan,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.programs.graph import (
        GraphInputs,
    )
    from deepmd.export.snapshot import (
        PreparedModel,
    )

_HOST = torch.device("cpu")


@dataclasses.dataclass(frozen=True)
class _Argument:
    value: torch.Tensor | None
    axes: dict[int, Any] | None


@dataclasses.dataclass
class TraceInputs:
    """Ordered lower arguments and their symbolic shapes.

    Optional slots of the ordinary ABI retain None. The compact
    ABI omits unused fields. Topologies occupy one run of flat inputs.
    """

    fields: dict[str, _Argument] = dataclasses.field(default_factory=dict)
    selection_limit: int | None = None
    preserve_holes: bool = False
    topology_names: tuple[str, ...] = ()
    exchange_names: tuple[str, ...] = ()
    topology_slice: slice = dataclasses.field(default_factory=lambda: slice(0, 0))

    def add(
        self,
        name: str,
        value: torch.Tensor | None,
        axes: dict[int, Any] | None = None,
    ) -> None:
        self.fields[name] = _Argument(value, axes if value is not None else None)

    @property
    def args(self) -> tuple[torch.Tensor | None, ...]:
        return tuple(field.value for field in self.fields.values())

    @property
    def dynamic_shapes(self) -> tuple[dict[int, Any] | None, ...]:
        return tuple(field.axes for field in self.fields.values())

    def named(
        self, args: tuple[torch.Tensor | None, ...] | None = None
    ) -> dict[str, Any]:
        """Bind the sample or its FX placeholders to the model's keyword arguments."""
        values = dict(
            zip(self.fields, self.args if args is None else args, strict=True)
        )
        if self.topology_names:
            fields = tuple(
                values.pop(key) for key in tuple(values)[self.topology_slice]
            )
            values["topologies"] = unflatten_topologies(self.topology_names, fields)
        return values

    def add_communication(self, nloc: int, nghost: int, nswap: int) -> None:
        """Describe a host exchange that copies local row zero into every ghost."""
        from deepmd.execution.runtime.communication import (
            ensure_comm_registered,
        )

        ensure_comm_registered()
        # The address table owns the int32 index buffer in its storage tail.
        # All swaps borrow the same zero indices. Only the first has work,
        # and its length is zero when the sample has no ghost rows.
        words = max(1, (nghost + 1) // 2)
        storage = torch.zeros(nswap + words, dtype=torch.int64, device=_HOST)
        addresses = storage[:nswap]
        addresses.fill_(storage[nswap:].data_ptr())
        counts = torch.zeros(nswap, dtype=torch.int32, device=_HOST)
        counts[:1] = nghost
        start = len(self.fields)
        swaps = {0: torch.export.Dim("nswap", min=0)}
        self.add("send_list", addresses, swaps)
        self.add("send_proc", torch.zeros_like(counts), swaps)
        self.add("recv_proc", torch.zeros_like(counts), swaps)
        self.add("send_num", counts, swaps)
        self.add("recv_num", counts.clone(), swaps)
        self.add("communicator", addresses.new_zeros(1))
        self.add("nlocal", counts.new_tensor(nloc))
        self.add("nghost", counts.new_tensor(nghost))
        self.exchange_names = tuple(self.fields)[start:]


def _topology_fields(
    topologies: dict[str, Topology], frames: Any, nodes: Any
) -> dict[str, _Argument]:
    """Follow the axis declarations of the model's ordered topology fields."""
    result = {}
    for name, topology in topologies.items():
        dims = {
            "frame": frames,
            "node": nodes,
            "entry": torch.export.Dim(f"{name}_entries", min=2),
            "slot": torch.export.Dim(f"{name}_slots", min=2),
            "k_point": torch.export.Dim(f"{name}_block_points", min=2),
        }
        for axis in ("mesh_1", "mesh_2", "mesh_3"):
            dims[axis] = 2 * _graph_dim(f"{name}_{axis}_half", 1, 2)
        for field in dataclasses.fields(topology):
            result[f"{name}_{field.name}"] = _Argument(
                getattr(topology, field.name),
                {i: dims[axis] for i, axis in topology.AXES[field.name].items()},
            )
    return result


def _graph_dim(name: str, minimum: int, components: int) -> torch.export.Dim:
    # Cells have nine components, forces and displacements three. The tensor's
    # signed-int64 element count bounds its row axis, including open-ended slices.
    return torch.export.Dim(
        name, min=minimum, max=torch.iinfo(torch.int64).max // components
    )


def graph_inputs(
    data: GraphInputs,
    *,
    canonical: bool = False,
    nswap: int | None = None,
    owner_index: torch.Tensor | None = None,
    token_count: torch.export.Dim | int | None = None,
    coord: torch.Tensor | None = None,
    box: torch.Tensor | None = None,
    topologies: dict[str, Topology] | None = None,
    border: dict[str, torch.Tensor] | None = None,
    n_global: torch.Tensor | None = None,
) -> TraceInputs:
    """Attach each sample tensor to the dynamic extents of its graph ABI."""
    graph = data.graph
    frames = 1 if nswap is not None else _graph_dim("nframes", 1, 9)
    ranked = graph.selection is not None
    molecular = graph.coord is not None
    # The virtual sites share their owner's spin, atom parameters and
    # communication plan. Graph indices and centers address both sites.
    paired = data.spin is not None and data.spin.shape[0] != data.atype.shape[0]
    sites = 2 if paired else 1
    atoms = _graph_dim("n_node_total", 0 if ranked else 1, 3 * sites)
    nodes = sites * atoms if paired else atoms
    # A ranked batch stores only selected candidates, including masked slots.
    # An isolated molecule without a local descriptor carries no edge rows.
    edges = (
        0
        if molecular and not ranked
        else _graph_dim(
            "nedge_storage" if canonical else "nedge", 0 if ranked else 2, 3
        )
    )
    inputs = TraceInputs(
        selection_limit=graph.selection.limit if ranked else None,
        preserve_holes=ranked and graph.selection.preserve_holes,
    )
    axes: dict[str, dict[int, Any] | None] = {
        "atype": {0: nodes},
        "n_node": {0: frames},
        "n_local": {0: frames},
        "edge_vec": {0: edges},
        "destination_row_ptr": {0: nodes + 1},
        "charge_spin": {0: frames},
        "n_global": {0: frames},
        "coord": {0: nodes},
    }
    if border is not None:
        axes["halo_send"] = {0: torch.export.Dim("n_halo_send", min=0)}
        axes["halo_swaps"] = {0: torch.export.Dim("n_halo_swap", min=0)}
    if canonical:
        # The byte carrier makes the index width a runtime property. A two-row
        # source CSR placeholder has independent extents from the physical CSR.
        axes.update(
            source={0: edges, 1: torch.export.Dim("index_word_bytes", min=4, max=8)},
            source_row_ptr={0: torch.export.Dim("n_source_row", min=2)},
            source_order={0: torch.export.Dim("n_source_order", min=2)},
            spin={0: nodes},
            communicator=None,
            box={0: frames},
        )
        if coord is not None and border is None:
            border = {"communicator": torch.zeros(1, dtype=torch.int64, device=_HOST)}
        compact = CanonicalInputs.from_graph(
            graph,
            atype=data.atype,
            spin=data.spin,
            charge_spin=data.charge_spin.double()
            if data.charge_spin is not None
            else None,
            coord=coord.double() if coord is not None else None,
            box=box.double() if box is not None else None,
            n_global=n_global,
            **(border or {}),
        )
        for name, value in compact.named_tensors():
            inputs.add(name, value, axes[name])
        return inputs

    axes.update(
        edge_index={1: edges},
        edge_mask={0: edges},
        # Destination-major producers can omit the identity permutation.
        # A program without source gathers also accepts an empty source order.
        destination_order={0: torch.export.Dim("n_destination_order", min=0)},
        source_order={0: torch.export.Dim("n_source_order", min=0)},
        source_row_ptr={0: nodes + 1},
        spin={0: atoms},
        fparam={0: frames},
        aparam={0: atoms},
        centers={0: nodes},
        displacements={0: edges},
        sources={0: edges},
        token_mask={0: frames, 1: token_count} if token_count is not None else {},
    )
    for name, value in data.named_tensors(magnetic=data.spin is not None):
        inputs.add(name, value, axes[name])
    topology = _topology_fields(topologies, frames, nodes) if topologies else {}
    exchange = TraceInputs()
    if nswap is not None:
        owned = int(graph.n_local[0]) // sites
        exchange.add_communication(owned, data.atype.numel() // sites - owned, nswap)
    inputs.fields.update(
        graph_tail(
            owner_index=("owner_index", _Argument(owner_index, {0: atoms}))
            if owner_index is not None
            else None,
            communicator=("communicator", _Argument(border["communicator"], None))
            if border is not None
            else None,
            topologies=tuple(topology.items()),
            halo=tuple(
                (name, _Argument(border[name], axes[name]))
                for name in ("halo_send", "halo_swaps")
            )
            if border is not None
            else (),
            exchange=tuple(exchange.fields.items()),
            n_global=("n_global", _Argument(n_global, axes["n_global"]))
            if n_global is not None
            else None,
        )
    )
    inputs.exchange_names = exchange.exchange_names
    if topology:
        start = tuple(inputs.fields).index(next(iter(topology)))
        inputs.topology_names = tuple(topologies)
        inputs.topology_slice = slice(start, start + len(topology))
    return inputs


def _token_axis(meta: dict[str, Any]) -> torch.export.Dim | int:
    # Each complete sequence includes a start token and an end token.
    # A fixed-width distance head bounds the padded sequence length.
    minimum = meta["min_frame_size"] + 2
    maximum = meta["max_frame_size"]
    if maximum is None:
        return _graph_dim("n_tokens", minimum, 3)
    if minimum == maximum + 2:
        return minimum
    return torch.export.Dim("n_tokens", min=minimum, max=maximum + 2)


def _validate_bounded_sample(graph: NeighborGraph, meta: dict[str, Any]) -> None:
    """Check the traced geometry against the contract used by external builders."""
    if graph.n_local is None:
        raise ValueError("A deployment graph requires explicit local node counts")
    if (graph.coord is not None) != meta["graph_reads_coord"] or (
        graph.token_mask is not None
    ) != meta["graph_reads_coord"]:
        raise ValueError("Graph sample and metadata disagree on molecular inputs")
    selection = graph.selection
    limit = selection.limit if selection is not None else None
    if limit != meta.get("graph_selection_limit"):
        raise ValueError("Graph sample and metadata disagree on the selection limit")
    if selection is not None and (
        (selection.displacements is not None) != meta["graph_reads_displacements"]
        or (selection.sources is not None) != meta["graph_reads_sources"]
        or selection.centers.dtype != getattr(torch, meta["graph_coord_dtype"])
        or graph.edge_vec.dtype != getattr(torch, meta["graph_edge_dtype"])
    ):
        raise ValueError("Graph sample and metadata disagree on selected geometry")


def trace_inputs(prepared: PreparedModel, *, with_comm: bool) -> TraceInputs:
    """Build a representative batch for a local or distributed trace."""
    snapshot, meta = prepared.snapshot, prepared.metadata
    model = snapshot.model
    profile = prepared.cuda_profile if not with_comm else None
    canonical = snapshot.route is not None
    dtype = torch.float32 if canonical else torch.float64
    if meta["bounded_neighbors"]:
        dtype = getattr(torch, meta["graph_coord_dtype"])
    sample = build_graph_sample(
        model,
        dtype=dtype,
        device=_HOST,
        edge_dtype=getattr(torch, meta["graph_edge_dtype"]),
        nloc=profile.sample_atoms
        if profile is not None
        else CUDAFreezeProfile.sample_atoms,
        single_frame=with_comm,
        want_fparam=not canonical,
        want_aparam=not canonical,
        want_spin=meta["is_spin"],
        topology_names=()
        if canonical or with_comm
        else tuple(meta.get("topologies", ())),
    )
    graph = sample.inputs.graph
    if meta["bounded_neighbors"]:
        _validate_bounded_sample(graph, meta)
    border = None
    if meta["graph_main_halo"]:
        from deepmd.execution.runtime.communication import (
            ensure_border_exchange_registered,
        )

        ensure_border_exchange_registered()
        border = synthetic_border_plan(
            sample.inputs.atype.numel(), sample.border_sizes, _HOST
        )

    n_global = None
    if meta.get("graph_reads_n_global"):
        # The global number of atoms may differ from both the owned and the
        # halo-inclusive counts and remains a separate device input.
        n_global = torch.full_like(graph.n_node, sample.nloc + 1)
    owner_index = None
    if meta["graph_reads_owner"] and not with_comm:
        owner_index = torch.arange(
            sample.coord.shape[0], dtype=torch.int64, device=_HOST
        )
    frame_geometry = meta.get("canonical_has_long_range")
    return graph_inputs(
        sample.inputs,
        canonical=canonical,
        nswap=sample.border_sizes[1] if with_comm else None,
        owner_index=owner_index,
        token_count=_token_axis(meta) if graph.coord is not None else None,
        coord=sample.coord if frame_geometry else None,
        box=sample.box if frame_geometry else None,
        topologies=sample.topologies,
        border=border,
        n_global=n_global,
    )
