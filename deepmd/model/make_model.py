# SPDX-License-Identifier: LGPL-3.0-or-later
from contextlib import (
    nullcontext,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel import (
    FittingOutputDef,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.model.make_model import (
    ModelBase,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.kernels.utils import (
    fused_energy_force_enabled,
    parameter_device,
)
from deepmd.model.module import (
    Module,
)

from .coordinate_virial import (
    CoordinateVirial,
)
from .edge_transform_output import (
    fit_output_to_model_output_graph,
    releaf_topologies,
)
from .vacuum import (
    cached_vacuum_bias,
    static_vacuum_bias,
    uses_fp64_vacuum,
)

if TYPE_CHECKING:
    from deepmd.execution.neighbor.canonical_graph import (
        BorderPlan,
    )


def bind_edge_geometry(graph: NeighborGraph, vectors: torch.Tensor) -> None:
    """Bind endpoint differences and mixed-precision images to one pullback."""
    graph.edge_vec = vectors
    selection = graph.selection
    if selection is not None and selection.sources is not None:
        # Children cast both endpoints before subtracting. Link the original
        # images to the displacement leaf without reconstructing rounded values.
        delta = vectors - vectors.detach()
        graph.selection = replace(
            selection,
            sources=selection.sources.detach() + delta,
            centers=selection.centers.detach(),
        )


def fused_atom_bias(atomic_model: Any, learned: Any) -> torch.Tensor:
    """Collect the per-type energy bias a fused pipeline adds to every atom.

    The fitting net carries its own bias and every atomic model an output
    bias; a bridged composition keeps the statistics on the composition and
    leaves the one of its learned part at zero, so the sum covers both forms.

    Parameters
    ----------
    atomic_model : BaseAtomicModel
        Atomic model of the evaluated model.
    learned : DPAtomicModel
        Its learned descriptor-fitting part, which is ``atomic_model`` itself
        unless the model is a bridged composition.

    Returns
    -------
    torch.Tensor
        Energy bias with shape ``(ntypes,)`` in eV.
    """
    fitting = learned.fitting_net
    static = uses_fp64_vacuum(learned)
    bias = cached_vacuum_bias(learned) if static else fitting.bias_atom_e
    atom_bias = bias[:, 0] + atomic_model.out_bias[0, :, 0]
    if learned is not atomic_model:
        atom_bias = atom_bias + learned.out_bias[0, :, 0]
    # Tracing and autograd require tensor operations on the live parameters.
    if not static and fitting.vacuum_ref and fitting.uniform_conditioning():
        descriptor, site_energy = learned._vacuum_descriptor_and_energy()
        onsite_energy = learned._vacuum_onsite_spin_energy(bias.dtype, bias.device)
        atom_bias = atom_bias - fitting.vacuum_property(descriptor)[:, 0]
        for energy in (site_energy, onsite_energy):
            if energy is not None:
                atom_bias = atom_bias - energy[:, 0].to(atom_bias)
    return atom_bias


def _coordinate_derivatives(
    definition: FittingOutputDef,
    request: frozenset[str] | None,
    *,
    second_derivatives: bool,
    do_atomic_virial: bool,
    compute_virial: bool = True,
) -> tuple[bool, bool, bool]:
    """Resolve force, frame virial and site virial work on either geometry."""
    fields = definition.get_data().values()
    force = (second_derivatives or request is None or "force" in request) and any(
        v.r_differentiable for v in fields
    )
    atomic = do_atomic_virial and (request is None or "atom_virial" in request)
    virial = (
        compute_virial
        and (atomic or request is None or "virial" in request)
        and any(v.c_differentiable for v in fields)
    )
    return force, virial, atomic and virial


def _fused_energy_force_graph(
    model: Any,
    graph: Any,
    atype: torch.Tensor,
    do_atomic_virial: bool,
    spin: torch.Tensor | None = None,
    request: frozenset[str] | None = None,
) -> dict[str, torch.Tensor] | None:
    """Evaluate fused inference with the atomic masks and folded reference bias."""
    am = model.atomic_model
    parts = am.fused_decomposition()
    if parts is None or parts[0] is None or parts[0].has_long_range():
        # The descriptor pipelines evaluate no long-range module.
        return None
    learned, pair_potential = parts
    desc, fit = learned.descriptor, learned.fitting_net
    fused = getattr(desc, "fused_energy_force_graph", None)
    if fused is None:
        return None
    options: dict[str, Any] = {}
    if request is not None and "force" not in request:
        if (
            do_atomic_virial
            or "virial" in request
            or spin is not None
            or pair_potential is not None
            or not getattr(desc, "supports_fused_energy_only", False)
        ):
            return None
        options["compute_force"] = False
    if pair_potential is not None:
        options["pair_table"] = pair_potential.pair_table
    if fit.vacuum_ref and not fit.uniform_conditioning():
        # The reference varies between atoms while the operators take a
        # per-type bias only, so such a model uses the autograd lower.
        return None
    graph, atype, output_mask = am._prepare_graph_inputs(graph, atype)
    atom_bias = fused_atom_bias(am, learned)
    out = fused(
        fit,
        graph,
        atype,
        output_mask,
        atom_bias,
        do_atomic_virial,
        spin,
        **options,
    )
    if out is None:
        return None
    # Every implementation returns the same six outputs; a descriptor without
    # native spin leaves the magnetic force empty.
    energy, atom_energy, force, virial, atom_virial, force_mag = out
    var = fit.var_name
    ret = {
        var: atom_energy,
        var + "_redu": energy,
        "mask": output_mask.to(torch.int32),
    }
    if request is not None and "force" not in request:
        return ret
    n = atype.shape[0]
    nf = graph.n_node.shape[0]
    ret[var + "_derv_r"] = force.reshape(n, 1, 3)
    ret[var + "_derv_c_redu"] = virial.reshape(nf, 1, 9)
    if force_mag.ndim == 2:
        ret[var + "_derv_r_mag"] = force_mag.reshape(n, 1, 3)
    elif spin is not None:
        # A moment was supplied but this descriptor emits no magnetic force,
        # so the fused result is incomplete and the caller must fall back.
        return None
    if do_atomic_virial:
        ret[var + "_derv_c"] = atom_virial.reshape(n, 1, 9)
    return ret


def check_owned_frames(
    n_node: torch.Tensor,
    n_local: torch.Tensor | None,
    communicator: torch.Tensor | None = None,
    periodic_marks: torch.Tensor | None = None,
) -> None:
    """Reject halo nodes in the non-periodic frames of a single domain with a long-range module.

    The module sums over every pair of atoms of a non-periodic frame, so a
    frame that one domain holds whole owns all its nodes; halo nodes would
    carry no charge and remove their interactions from the sum. Across the
    domains of a communicator, every domain owns its share of the frame
    instead. The halo nodes of a periodic frame are images of its atoms,
    which carry no charge: the reciprocal-space sum holds the images itself.
    The counts are read eagerly only: a traced lower receives them from
    callers that check them.

    Parameters
    ----------
    n_node
        Per-frame node counts with shape ``(nf,)``.
    n_local
        Per-frame owned node counts with shape ``(nf,)``, or ``None``.
    communicator
        The communicator input of the compact lower, a CPU tensor holding the
        address of an MPI_Comm handle or zero, or ``None`` for a single domain.
    periodic_marks
        A tensor with a nonzero entry when the frames are periodic, such as
        their cells or the frame mask of a reciprocal-space topology, or
        ``None`` for non-periodic frames. It is read only after the fake
        check, so that a traced lower computes nothing on it.

    Raises
    ------
    ValueError
        If a non-periodic frame of a single domain carries halo nodes.
    """
    from torch._subclasses.fake_tensor import (
        is_fake,
    )

    if n_local is None or n_local is n_node or is_fake(n_local):
        return
    if communicator is not None and int(communicator.reshape(-1)[0]) != 0:
        return
    if periodic_marks is not None and bool(torch.any(periodic_marks != 0)):
        return
    if not torch.equal(n_local, n_node):
        raise ValueError(
            "a model with a long-range module evaluates complete non-periodic "
            "frames on a single domain, whose graph owns every node (n_local "
            f"== n_node), but got n_local {n_local.tolist()} for n_node "
            f"{n_node.tolist()}"
        )


def _reciprocal_masks(topologies: dict[str, Any]) -> torch.Tensor | None:
    """The mask of the reciprocal-space topology, true on periodic entries, or ``None``."""
    from deepmd.dpmodel.neighbor.graph import (
        PairGraph,
    )

    masks = [
        topology.mask
        for topology in topologies.values()
        if not isinstance(topology, PairGraph)
    ]
    return masks[0] if masks else None


class TorchModel(Module, ModelBase):
    """Evaluate atomic models with PyTorch autograd and deployment lowers."""

    def fold_vacuum_reference(self) -> None:
        """Fold static deployment biases before resolving conditioned tables."""
        for atomic in self.modules():
            if isinstance(atomic, DPAtomicModel) and uses_fp64_vacuum(atomic):
                atomic.fitting_net.bias_atom_e = static_vacuum_bias(atomic)
                atomic.fitting_net.vacuum_ref = False
        super().fold_vacuum_reference()

    @property  # type: ignore[override]
    def min_nbor_dist(self) -> float | None:
        """Minimum neighbor distance, stored as a buffer (survives serialization).

        A value of ``-1.0`` represents an unset distance in a checkpoint.
        """
        value = self._min_nbor_dist.item()
        return None if value == -1.0 else value

    @min_nbor_dist.setter
    def min_nbor_dist(self, value: float | None) -> None:
        distance = -1.0 if value is None else float(value)
        existing = self._buffers.get("_min_nbor_dist")
        device = existing.device if existing is not None else parameter_device()
        self.register_buffer(
            "_min_nbor_dist",
            torch.tensor(distance, dtype=torch.float64, device=device),
        )

    def change_out_bias(self, *args: Any, **kwargs: Any) -> None:
        """Change the output bias from the statistics of the evaluated model.

        A training forward may differ from the model it trains: merge-aware
        training evaluates a share of the frames without the element
        weights of an MoE model. The statistics are those of the model in
        evaluation mode, whatever the mode it is called in.
        """
        training = self.training
        self.eval()
        try:
            super().change_out_bias(*args, **kwargs)
        finally:
            self.train(training)

    def observe_contacts(self, graph: Any, atype: torch.Tensor) -> None:
        """Record the contacts of a training graph before it is evaluated.

        A bridged learned part clamps the separations it reads below the
        data edges of its training data; recording every training graph
        first reads each batch with the edges that include its contacts.

        Parameters
        ----------
        graph
            Neighbor graph of the batch.
        atype
            Flat types of its nodes with shape (N,).
        """
        if self.training:
            self.atomic_model.observe_contacts(graph, atype)

    def call_common(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        neighbor_list: Any | None = None,
        neighbor_graph_method: str | None = None,
        spin: torch.Tensor | None = None,
        request: frozenset[str] | None = None,
        grid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a rectangular batch on the caller's physical atom axis."""
        from deepmd.execution.graph import (
            internal_graph_output,
        )

        return internal_graph_output(
            self,
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            neighbor_list=neighbor_list,
            neighbor_graph_method=neighbor_graph_method,
            spin=spin,
            grid=grid,
            request=request,
        )

    forward_common = call_common

    def forward_common_lower_graph(
        self,
        graph: NeighborGraph,
        atype: torch.Tensor,
        *,
        do_atomic_virial: bool = False,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        comm_dict: "dict[str, torch.Tensor] | BorderPlan | None" = None,
        topologies: dict[str, Any] | None = None,
        hvp_probes: torch.Tensor | None = None,
        compute_virial: bool = True,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the requested atomic fields and geometric responses.

        Atomic outputs use a flat node axis. Frame reductions and their
        derivatives include only owned centers. Full neighborhoods attribute
        each edge virial to its source. Selected neighborhoods retain the
        site-centered decomposition when atomic virials are requested.
        BatchGraph restores the frame layout at the model boundary.

        Parameters
        ----------
        graph
            Flat node and edge geometry with per-frame counts, ownership,
            selected neighborhoods and any device layout. Complete isolated
            molecules also carry coordinates and a token mask.
        atype
            Local and halo atom types with shape (N,).
        do_atomic_virial
            Whether to also return the per-atom virial ``<var>_derv_c``.
        fparam
            Frame parameter, ``(nf, ndf)``.
        aparam
            Atomic parameter, ``(N, nda)`` -- FLAT on the node axis like
            every per-node tensor of the graph ABI (on extended-region
            multi-rank graphs the ghost rows are included; their values
            are inert under the owned-node mask).
        charge_spin
            Optional electronic condition with shape (nf, 2).
        spin
            Optional native spin with shape (N, 3). Its negative energy
            gradient gives the magnetic force.
        comm_dict
            Border plan or communication tensors for cross-rank exchange.
        topologies
            The topologies the atomic model declares by
            ``required_topologies()``, built on the node axis of the
            graph. The geometry fields every topology names in its
            ``LEAVES`` become autograd leaves next to ``edge_vec``, and
            force and virial include their pullbacks. ``None`` (default)
            for models declaring none.
        hvp_probes
            Cartesian directions with shape (N, 3, K) for a scalar energy.
            Each column receives a Hessian-vector product on the node axis.
        compute_virial
            Whether to assemble virials from coordinate derivatives.
            Fused energy-force operators may produce them unconditionally.
        hessian_layout
            Compact-to-rectangular node indices and the padded number of
            atoms per frame. Requests the full Cartesian Hessian in the
            original rectangular layout.
        request
            Public fields needed by the caller. The default requests all fields.

        Returns
        -------
        dict
            Flat model dict: ``<var>`` (N, *shape), ``<var>_redu``
            (nf, *shape), and -- for ``r_differentiable`` outputs --
            ``<var>_derv_r`` (N, *shape, 3), ``<var>_derv_c_redu``
            (nf, *shape, 9), and -- when ``do_atomic_virial`` --
            ``<var>_derv_c`` (N, *shape, 9).
        """
        n_node, n_local = graph.n_node, graph.n_local
        selection, coord = graph.selection, graph.coord
        edge_vec = graph.edge_vec
        if coord is not None:
            check_owned_frames(n_node, n_local)
        if topologies:
            if comm_dict is not None:
                raise NotImplementedError(
                    "the long-range topologies describe complete systems; "
                    "a domain-decomposed system is not supported"
                )
            check_owned_frames(
                n_node, n_local, periodic_marks=_reciprocal_masks(topologies)
            )
        second_derivatives = hvp_probes is not None or hessian_layout is not None
        definition = self.atomic_output_def()
        if (
            not self.training
            and selection is None
            and coord is None
            and "energy" in definition.keys()
            and definition["energy"].r_differentiable
            and not second_derivatives
            and fused_energy_force_enabled()
        ):
            fused = _fused_energy_force_graph(
                self, graph, atype, do_atomic_virial, spin, request
            )
            if fused is not None:
                return fused
        compute_force, compute_virial, do_atomic_virial = _coordinate_derivatives(
            definition,
            request,
            second_derivatives=second_derivatives,
            do_atomic_virial=do_atomic_virial,
            compute_virial=compute_virial,
        )
        if topologies and (compute_force or compute_virial):
            topologies = releaf_topologies(topologies)
        magnetic = spin is not None and (request is None or "force_mag" in request)
        if spin is not None:
            spin = spin.detach().requires_grad_(magnetic)
        # Local predictions can feed a differentiable outer potential. Only
        # the owner of the geometric pullback creates fresh leaves.
        if compute_force or compute_virial:
            # Geometry leaves are local to this request. The same graph may
            # also be used by another task or a subsequent evaluation.
            graph = replace(graph)
            if coord is not None:
                graph.coord = (
                    coord
                    if coord.requires_grad
                    else coord.detach().requires_grad_(True)
                )
                if selection is not None:
                    # Isolated molecules share one coordinate leaf across
                    # global attention and local descriptor components.
                    src, dst = graph.edge_index
                    centers = graph.coord
                    graph.selection = replace(
                        selection,
                        centers=centers,
                        sources=centers[src] if selection.sources is not None else None,
                    )
                    endpoints = centers.to(graph.edge_vec.dtype)
                    graph.edge_vec = endpoints[src] - endpoints[dst]
            else:
                # A caller can differentiate a local potential through its
                # selected image displacements. Full graphs own independent leaves.
                if selection is None or not edge_vec.requires_grad:
                    edge_vec = edge_vec.detach().requires_grad_(True)
                bind_edge_geometry(graph, edge_vec)
        with (
            MatmulPrecisionPolicy(enable_tf32=False).projected("exact")
            if second_derivatives
            else nullcontext()
        ):
            atomic_ret = self.atomic_model(
                graph,
                atype,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                spin=spin,
                comm_dict=comm_dict,
                topologies=topologies,
            )
            return fit_output_to_model_output_graph(
                atomic_ret,
                definition,
                graph,
                coordinate_virial=CoordinateVirial(
                    selection.centers,
                    self.atomic_model.uses_multihop_geometry(),
                )
                if selection is not None and do_atomic_virial
                else None,
                do_atomic_virial=do_atomic_virial,
                create_graph=self.training,
                hvp_probes=hvp_probes,
                hessian_layout=hessian_layout,
                compute_virial=compute_virial,
                mask=atomic_ret["mask"] if "mask" in atomic_ret else None,
                spin_leaf=spin if magnetic else None,
                compute_force=compute_force,
                # Assemble force / virial in the INPUT (edge leaf) precision,
                # consistent with the dpmodel backend's graph path and free
                # of any assumption about the atomic model's internals.
                force_precision=edge_vec.dtype,
                # Bound the per-node scatter by the INPUT node axis (the symbol
                # ``edge_index`` indexes into), not the re-derived fitting-output
                # shape -- avoids a CUDA out-of-bounds device-assert under
                # dynamic-edge torch.export. See fit_output_to_model_output_graph.
                node_capacity=atype.shape[0],
                topologies=topologies,
            )
