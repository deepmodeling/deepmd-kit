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
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.pt_expt.execution.compat import (
    forbidden_dims_from_model,
    next_safe_prime,
)
from deepmd.pt_expt.execution.samples import (
    build_graph_sample,
    sample_geometry,
    synthetic_border_plan,
)
from deepmd.pt_expt.export.aoti import (
    CUDAFreezeProfile,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    canonical_index_bytes,
    canonical_index_dtype,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.pt_expt.execution.graph import (
        GraphInputs,
    )
    from deepmd.pt_expt.export.snapshot import (
        PreparedModel,
    )

_HOST = torch.device("cpu")


@dataclasses.dataclass(frozen=True)
class _Argument:
    value: torch.Tensor | None
    axes: dict[int, Any] | None
    host: bool


@dataclasses.dataclass
class TraceInputs:
    """Ordered lower arguments and their symbolic shapes and placement.

    Optional slots of the dense and graph ABIs retain None. The compact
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
        *,
        host: bool = False,
    ) -> None:
        self.fields[name] = _Argument(value, axes if value is not None else None, host)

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

    def add_topologies(
        self, topologies: dict[str, Topology], frames: Any, nodes: Any
    ) -> None:
        """Follow the axis declarations of the model's ordered topology fields."""
        start = len(self.fields)
        self.topology_names = tuple(topologies)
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
                self.add(
                    f"{name}_{field.name}",
                    getattr(topology, field.name),
                    {i: dims[axis] for i, axis in topology.AXES[field.name].items()},
                )
        self.topology_slice = slice(start, len(self.fields))

    def add_communication(self, nloc: int, nghost: int, nswap: int) -> None:
        """Describe a host exchange that copies local row zero into every ghost."""
        from deepmd.pt_expt.execution.communication import (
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
        self.add_exchange(
            {
                "send_list": addresses,
                "send_proc": torch.zeros_like(counts),
                "recv_proc": torch.zeros_like(counts),
                "send_num": counts,
                "recv_num": counts.clone(),
                "communicator": torch.zeros(1, dtype=torch.int64, device=_HOST),
                "nlocal": torch.tensor(nloc, dtype=torch.int32, device=_HOST),
                "nghost": torch.tensor(nghost, dtype=torch.int32, device=_HOST),
            }
        )

    def add_exchange(self, comm: dict[str, torch.Tensor]) -> None:
        """Bind the host exchange tensors with a common dynamic swap axis."""
        start = len(self.fields)
        swaps = {0: torch.export.Dim("nswap", min=0)}
        for name in ("send_list", "send_proc", "recv_proc", "send_num", "recv_num"):
            self.add(name, comm[name], swaps, host=True)
        for name in ("communicator", "nlocal", "nghost"):
            self.add(name, comm[name], host=True)
        self.exchange_names = tuple(self.fields)[start:]


def _graph_dim(name: str, minimum: int, components: int) -> torch.export.Dim:
    # Cells have nine components, forces and displacements three. The tensor's
    # signed-int64 element count bounds its row axis, including open-ended slices.
    return torch.export.Dim(
        name, min=minimum, max=torch.iinfo(torch.int64).max // components
    )


def nlist_inputs(
    extended_coord: torch.Tensor,
    extended_atype: torch.Tensor,
    nlist: torch.Tensor,
    mapping: torch.Tensor,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    *,
    model_nnei: int,
    extended_spin: torch.Tensor | None = None,
    nswap: int | None = None,
) -> TraceInputs:
    """Describe the dense lower, including periodic images of virtual spins."""
    frames = 1 if nswap is not None else torch.export.Dim("nframes", min=1)
    images = torch.export.Dim("nall", min=1)
    nodes = torch.export.Dim("nloc", min=1)
    neighbors = torch.export.Dim("nnei", min=max(1, model_nnei))
    ext = {0: frames, 1: images}
    inputs = TraceInputs()
    inputs.add("extended_coord", extended_coord, ext)
    inputs.add("extended_atype", extended_atype, ext)
    if extended_spin is not None:
        inputs.add("extended_spin", extended_spin, ext)
    inputs.add("nlist", nlist, {0: frames, 1: nodes, 2: neighbors})
    inputs.add("mapping", mapping, ext)
    inputs.add("fparam", fparam, {0: frames})
    inputs.add("aparam", aparam, {0: frames, 1: nodes})
    inputs.add("charge_spin", charge_spin, {0: frames})
    if nswap is not None:
        inputs.add_communication(
            nlist.shape[1], extended_atype.shape[1] - nlist.shape[1], nswap
        )
    return inputs


def nlist_sample(
    model: torch.nn.Module,
    *,
    nframes: int = 1,
    nloc: int = 7,
    neighbor_padding: int = 0,
    device: torch.device = _HOST,
    has_spin: bool = False,
    nswap: int | None = None,
) -> TraceInputs:
    """Construct a periodic dense example with optional masked neighbor slots."""
    positions, types, cell = sample_geometry(
        model, nframes=nframes, nloc=nloc, dtype=torch.float64, device=_HOST
    )
    rcut, sel = model.get_rcut(), model.get_sel()
    coord, atype, mapping = extend_coord_with_ghosts(
        positions.numpy(), types.numpy(), cell.numpy(), rcut
    )
    neighbors = build_neighbor_list(
        coord, atype, nloc, rcut, sel, distinguish_types=not model.mixed_types()
    )
    nlist = torch.as_tensor(neighbors, dtype=torch.int64, device=device)
    if neighbor_padding:
        nlist = torch.nn.functional.pad(nlist, (0, neighbor_padding), value=-1)
    extended = torch.as_tensor(coord.reshape(nframes, -1, 3), device=device)

    def zeros(*shape: int) -> torch.Tensor | None:
        return extended.new_zeros(shape) if shape[-1] else None

    return nlist_inputs(
        extended,
        torch.as_tensor(atype, dtype=torch.int64, device=device),
        nlist,
        torch.as_tensor(mapping, dtype=torch.int64, device=device),
        zeros(nframes, model.get_dim_fparam()),
        zeros(nframes, nloc, model.get_dim_aparam()),
        zeros(nframes, model.get_dim_chg_spin()),
        model_nnei=sum(sel),
        extended_spin=torch.zeros_like(extended) if has_spin else None,
        nswap=nswap,
    )


def graph_inputs(
    graph: GraphInputs,
    *,
    canonical: bool = False,
    nswap: int | None = None,
    owner_index: torch.Tensor | None = None,
    token_count: torch.export.Dim | int | None = None,
    coord: torch.Tensor | None = None,
    box: torch.Tensor | None = None,
    topologies: dict[str, Topology] | None = None,
    border: dict[str, torch.Tensor] | None = None,
    comm: dict[str, torch.Tensor] | None = None,
    n_global: torch.Tensor | None = None,
) -> TraceInputs:
    """Attach each sample tensor to the dynamic extents of its graph ABI."""
    with_comm = comm is not None or nswap is not None
    frames = 1 if with_comm else _graph_dim("nframes", 1, 9)
    ranked = graph.selection is not None
    molecular = graph.coord is not None
    # The virtual sites share their owner's spin, atom parameters and
    # communication plan. Graph indices and centers address both sites.
    paired = graph.spin is not None and graph.spin.shape[0] != graph.atype.shape[0]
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
    if canonical:
        inputs.add("atype", graph.atype, {0: nodes})
        inputs.add("n_node", graph.n_node, {0: frames})
        inputs.add("n_local", graph.n_local, {0: frames})
        # The byte carrier makes the index width a runtime property. A two-row
        # source CSR placeholder has independent extents from the physical CSR.
        width = torch.export.Dim("index_word_bytes", min=4, max=8)
        source = graph.edge_index[0].to(canonical_index_dtype(graph.atype.numel()))
        inputs.add("source", canonical_index_bytes(source), {0: edges, 1: width})
        inputs.add("edge_vec", graph.edge_vec, {0: edges})
        inputs.add("destination_row_ptr", graph.destination_row_ptr, {0: nodes + 1})
        inputs.add(
            "source_row_ptr",
            graph.source_row_ptr,
            {0: torch.export.Dim("n_source_row", min=2)},
        )
        inputs.add(
            "source_order",
            graph.source_order,
            {0: torch.export.Dim("n_source_order", min=2)},
        )
        if graph.spin is not None:
            inputs.add("spin", graph.spin, {0: nodes})
        if graph.charge_spin is not None:
            inputs.add("charge_spin", graph.charge_spin.double(), {0: frames})
    else:
        axes = {
            "atype": {0: nodes},
            "n_node": {0: frames},
            "n_local": {0: frames},
            "edge_index": {1: edges},
            "edge_vec": {0: edges},
            "edge_mask": {0: edges},
            # Destination-major producers can omit the identity permutation.
            # A program without source gathers also accepts an empty source order.
            "destination_order": {0: torch.export.Dim("n_destination_order", min=0)},
            "destination_row_ptr": {0: nodes + 1},
            "source_order": {0: torch.export.Dim("n_source_order", min=0)},
            "source_row_ptr": {0: nodes + 1},
            "spin": {0: atoms},
            "fparam": {0: frames},
            "aparam": {0: atoms},
            "charge_spin": {0: frames},
            "centers": {0: nodes},
            "displacements": {0: edges},
            "sources": {0: edges},
            "coord": {0: nodes},
            "token_positions": {0: token_count} if token_count is not None else {},
        }
        magnetic = graph.spin is not None
        names = graph.program_fields(
            magnetic=magnetic, ranked=ranked, molecular=molecular
        )
        values = graph.tensor_args(magnetic=magnetic)
        for name, value in zip(names, values, strict=True):
            inputs.add(name, value, axes[name])
    if owner_index is not None:
        inputs.add("owner_index", owner_index, {0: atoms})
    if coord is not None:
        inputs.add("coord", coord.double(), {0: nodes})
    if coord is not None or border is not None:
        communicator = (
            border["communicator"]
            if border is not None
            else torch.zeros(1, dtype=torch.int64, device=_HOST)
        )
        inputs.add("communicator", communicator, host=True)
    if box is not None:
        inputs.add("box", box.double(), {0: frames}, host=True)
    if topologies:
        inputs.add_topologies(topologies, frames, nodes)
    if border is not None:
        inputs.add(
            "halo_send",
            border["halo_send"],
            {0: torch.export.Dim("n_halo_send", min=0)},
        )
        inputs.add(
            "halo_swaps",
            border["halo_swaps"],
            {0: torch.export.Dim("n_halo_swap", min=0)},
            host=True,
        )
    if comm is not None:
        inputs.add_exchange(comm)
    elif nswap is not None:
        owned = int(graph.n_local[0]) // sites
        inputs.add_communication(owned, graph.atype.numel() // sites - owned, nswap)
    if n_global is not None:
        inputs.add("n_global", n_global, {0: frames})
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


def _validate_bounded_sample(graph: GraphInputs, meta: dict[str, Any]) -> None:
    """Check the traced geometry against the contract used by external builders."""
    if graph.n_local is None:
        raise ValueError("A deployment graph requires explicit local node counts")
    if (graph.coord is not None) != meta["graph_reads_coord"] or (
        graph.token_positions is not None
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
    if not snapshot.graph:
        # make_fx unifies equal sample dimensions and specializes size one.
        # Only the example carries extra slots. The runtime minimum remains
        # the descriptor's selection width.
        sel = model.get_sel()
        capacity = sum(sel)
        taken = forbidden_dims_from_model(model)
        taken.update((*sel, capacity, model.get_dim_chg_spin()))
        nframes = 1 if with_comm else next_safe_prime(5, taken)
        taken.add(nframes)
        nloc = next_safe_prime(7, taken)
        # The cubic sample cell spans three cutoffs. One halo layer on
        # each face gives 27 copies of the local atoms, including the center.
        while 27 * nloc in taken:
            nloc = next_safe_prime(nloc + 1, taken)
        nnei = next_safe_prime(capacity, taken | {nloc})
        return nlist_sample(
            model,
            nframes=nframes,
            nloc=nloc,
            neighbor_padding=nnei - capacity,
            has_spin=meta["is_spin"],
            nswap=next_safe_prime(5, taken | {nloc, nnei}) if with_comm else None,
        )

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
    if meta["bounded_neighbors"]:
        _validate_bounded_sample(sample.inputs, meta)
    border = None
    if meta["graph_main_halo"]:
        from deepmd.pt_expt.execution.communication import (
            ensure_comm_registered,
        )

        ensure_comm_registered()
        border = synthetic_border_plan(
            sample.inputs.atype.numel(), sample.border_sizes, _HOST
        )

    n_global = None
    if meta.get("graph_reads_n_global"):
        # The global number of atoms may differ from both the owned and the
        # halo-inclusive counts and remains a separate device input.
        n_global = torch.full_like(sample.inputs.n_node, sample.nloc + 1)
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
        token_count=_token_axis(meta) if sample.inputs.coord is not None else None,
        coord=sample.coord if frame_geometry else None,
        box=sample.box if frame_geometry else None,
        topologies=sample.topologies,
        border=border,
        n_global=n_global,
    )
