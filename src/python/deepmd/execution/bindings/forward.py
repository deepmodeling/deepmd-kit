# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor models and the shared geometric response of their atomic predictions."""

import json
from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.device import (
    parameter_device,
)
from deepmd.dpmodel.array_api import (
    xp_type_indices,
)
from deepmd.dpmodel.atomic_model.geometry import (
    mask_graph_spin,
)
from deepmd.dpmodel.conditions import (
    bind_model_charge_spin,
)
from deepmd.dpmodel.model.atomic_binding import (
    AtomicModelBinding,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.nn.module import (
    Module,
)
from deepmd.dpmodel.output_def import (
    OutputRequest,
    get_deriv_name,
    get_deriv_name_mag,
    get_reduce_name,
)
from deepmd.execution.contract import (
    ModelParts,
)
from deepmd.execution.geometry.batch import (
    check_owned_frames,
)
from deepmd.execution.geometry.derivatives import (
    differentiable_geometry,
    fit_output_to_model_output_graph,
)
from deepmd.execution.geometry.topology import (
    releaf_topologies,
)
from deepmd.execution.geometry.virial import (
    CoordinateVirial,
)
from deepmd.execution.kernels.dispatch import (
    fused_energy_force_enabled,
)
from deepmd.execution.programs.compiler import (
    has_differentiable_input,
    has_module_hooks,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
    internal_graph_output,
)
from deepmd.execution.runtime.fx import (
    stop_gradient,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    parameter_gradients_enabled,
)
from deepmd.execution.vacuum import (
    fused_atom_bias,
)

if TYPE_CHECKING:
    from deepmd.execution.runtime.communication import (
        RowExchange,
    )


def _fused_energy_force_graph(
    model: Any,
    graph: Any,
    atype: torch.Tensor,
    fields: OutputRequest,
    spin: torch.Tensor | None = None,
) -> dict[str, torch.Tensor] | None:
    """Evaluate fused inference with the atomic masks and folded reference bias."""
    from deepmd.dpmodel.atomic_model import (
        BUILTIN_ATOMIC_MODELS,
    )
    from deepmd.dpmodel.composition import (
        BUILTIN_MODELS,
    )

    am = model.atomic_model
    parts = ModelParts.resolve(am)
    if parts is None or parts.learned.has_long_range():
        # The descriptor pipelines evaluate no long-range module.
        return None
    learned, pair_potential = parts
    if (
        type(model) not in BUILTIN_MODELS
        or type(am) not in BUILTIN_ATOMIC_MODELS
        or type(learned) not in BUILTIN_ATOMIC_MODELS
        or has_module_hooks(*model.modules())
    ):
        return None
    desc, fit = learned.descriptor, learned.fitting_net
    resolve = getattr(desc, "resolve_fused_energy_force", None)
    if resolve is None:
        return None
    if fit.vacuum_ref and not fit.uniform_conditioning():
        # A site-dependent vacuum reference requires autograd because
        # the fused operator accepts only per-type biases.
        return None
    fused = resolve(fit, graph, pair_potential)
    if fused is None:
        return None
    graph, atype, real, output_mask = am._prepare_graph_inputs(graph, atype)
    out = fused(
        graph,
        atype,
        output_mask,
        fused_atom_bias(am, learned),
        atype.shape[0],
        fields.atom_virial,
        spin=mask_graph_spin(spin, real) if spin is not None else None,
        pair_table=pair_potential.pair_table if pair_potential is not None else None,
    )
    # Every implementation returns the same six outputs; a descriptor without
    # native spin leaves the magnetic force empty.
    energy, atom_energy, force, virial, atom_virial, force_mag = out
    var = fit.var_name
    ret = {
        var: atom_energy,
        get_reduce_name(var): energy,
        "mask": output_mask.to(torch.int32),
    }
    n = atype.shape[0]
    force_key, virial_key = get_deriv_name(var)
    ret[force_key] = force.reshape(n, 1, 3)
    if fields.virial:
        ret[get_reduce_name(virial_key)] = virial.reshape(graph.n_node.shape[0], 1, 9)
    if fields.magnetic:
        if force_mag.ndim != 2:
            # A descriptor without magnetic response needs the autograd route.
            return None
        ret[get_deriv_name_mag(var)] = force_mag.reshape(n, 1, 3)
    if fields.atom_virial:
        ret[virial_key] = atom_virial.reshape(n, 1, 9)
    return ret


class AtomicPrediction(NamedTuple):
    """Node values and their geometric leaves on the physical atom axis.

    The input capacity bounds every scatter under symbolic tracing. It
    includes halo and padding rows even when an atomic output omits them.
    """

    values: dict[str, torch.Tensor]
    graph: NeighborGraph
    node_capacity: int
    spin: torch.Tensor | None
    coordinate_virial: CoordinateVirial | None


class GraphModel(Module):
    """Apply one derivative contract to ordinary and paired-site predictions."""

    def get_model_def_script(self) -> str:
        """Expose the same effective options to in-memory prediction and export."""
        if hasattr(self, "_definition"):
            return json.dumps(self.definition)
        return self.model_def_script

    def observe_contacts(self, graph: NeighborGraph, atype: torch.Tensor) -> None:
        """Update active contact limits before evaluating a training graph.

        In a bridged model, the current batch contributes to the distance
        thresholds applied to its own learned energy term.

        Parameters
        ----------
        graph
            Neighbor graph of the batch.
        atype
            Flat types of its nodes with shape (N,).
        """
        if self.training:
            self.atomic_model.observe_contacts(graph, atype)

    def _predict_atoms(
        self,
        inputs: GraphInputs,
        fields: OutputRequest,
        request: frozenset[str] | None,
        comm_dict: "dict[str, torch.Tensor] | RowExchange | None",
        topologies: dict[str, Any] | None,
        mat_draws: tuple[torch.Tensor | None, ...] | None,
    ) -> AtomicPrediction:
        """Evaluate the atomic model on its own Cartesian or displacement leaves."""
        graph, atype, spin, fparam, aparam, charge_spin = inputs
        selection = graph.selection
        if spin is not None and fields.magnetic and not spin.requires_grad:
            spin = stop_gradient(spin).requires_grad_(True)
        if fields.spatial:
            graph = differentiable_geometry(graph)
        values = self.atomic_model(
            graph,
            atype,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
            comm_dict=comm_dict,
            topologies=topologies,
            mat_draws=mat_draws,
        )
        projection = None
        if (
            selection is not None
            and fields.atom_virial
            and self.atomic_model.uses_multihop_geometry()
        ):
            projection = CoordinateVirial(selection.centers, True)
        return AtomicPrediction(values, graph, atype.shape[0], spin, projection)

    def forward_common_lower_graph(
        self,
        inputs: GraphInputs,
        *,
        do_atomic_virial: bool = False,
        comm_dict: "dict[str, torch.Tensor] | RowExchange | None" = None,
        topologies: dict[str, Any] | None = None,
        hvp_probes: torch.Tensor | None = None,
        compute_virial: bool = True,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        request: frozenset[str] | None = None,
        fields: OutputRequest | None = None,
        mat_draws: tuple[torch.Tensor | None, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the requested atomic fields and geometric responses.

        Atomic outputs use a flat node axis. Frame reductions and their
        derivatives include only owned centers. Full neighborhoods attribute
        each edge virial to its source. Selected neighborhoods retain the
        site-centered decomposition when atomic virials are requested.
        BatchGraph restores the frame layout at the model boundary.

        Parameters
        ----------
        inputs
            Geometry, atom types and conditions of the batch. The graph
            records the ownership of each frame and its selected images.
            Atomic conditions and magnetic moments use the physical atom
            axis, including halo rows. A virtual-site model has two graph
            nodes per physical atom.
        do_atomic_virial
            Whether to also return the per-atom virial ``<var>_derv_c``.
            Single-hop relative graphs require no redistribution. Multihop
            and Cartesian site-centered decompositions use three moment
            pullbacks per component and retain their parameter dependence
            when the requested response participates in training.
        comm_dict
            Border plan or communication tensors for cross-rank exchange.
            Virtual sites require a tensor dictionary indexed by physical atoms.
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
        fields
            Derivative selection when inference resolves it before building the graph.
        mat_draws
            Per-frame merge-aware training draws in learned-term order.

        Returns
        -------
        dict
            Flat model dict: ``<var>`` (N, *shape), ``<var>_redu``
            (nf, *shape), and -- for ``r_differentiable`` outputs --
            ``<var>_derv_r`` (N, *shape, 3), ``<var>_derv_c_redu``
            (nf, *shape, 9), and -- when ``do_atomic_virial`` --
            ``<var>_derv_c`` (N, *shape, 9).
        """
        graph, spin = inputs.graph, inputs.spin
        atype = xp_type_indices(inputs.atype)
        if atype is not inputs.atype:
            inputs = inputs._replace(atype=atype)
        if inputs.charge_spin is not None and not self.get_dim_chg_spin():
            # A fused evaluator reads the tables without calling the descriptor.
            inputs = inputs._replace(
                charge_spin=bind_model_charge_spin(
                    self.atomic_model, graph.n_node.shape[0], inputs.charge_spin
                )
            )
        if topologies and comm_dict is not None:
            raise NotImplementedError(
                "Long-range topologies require complete systems on a single domain."
            )
        if graph.coord is not None or topologies:
            check_owned_frames(
                graph.n_node,
                graph.n_local,
                topologies=topologies if graph.coord is None else None,
            )
        definition = self.atomic_output_def()
        if fields is None:
            fields = definition.request(
                request,
                self.output_kind,
                second_derivatives=hvp_probes is not None or hessian_layout is not None,
                do_atomic_virial=do_atomic_virial,
                compute_virial=compute_virial,
                magnetic=spin is not None,
            )
        has_grad_input = (
            not self.training
            and torch.is_grad_enabled()
            and (
                parameter_gradients_enabled()
                or has_differentiable_input(
                    inputs.tensor_args(),
                    topologies,
                    hvp_probes,
                    detach_topology_leaves=fields.spatial,
                )
            )
        )
        if (
            not self.training
            and not has_grad_input
            and graph.selection is None
            and graph.coord is None
            and definition.is_energy()
            and fields.force
            and not fields.second
            and fused_energy_force_enabled()
        ):
            fused = _fused_energy_force_graph(self, graph, atype, fields, spin)
            if fused is not None:
                return fused
        if topologies and fields.spatial:
            topologies = releaf_topologies(topologies)

        # A geometric derivative needs a local autograd tape even when the
        # caller only consumes values. The tape must include the binding of
        # image endpoints and the displacement of virtual spin sites.
        local_grad = not torch.is_grad_enabled() and fields.needs_derivatives
        higher_order = fields.second or (has_grad_input and fields.needs_derivatives)
        with (
            torch.enable_grad() if local_grad else nullcontext(),
            MatmulPrecisionPolicy(
                enable_tf32=False,
                device=graph.edge_vec.device,
                eval_precision="highest",
            ).projected("exact")
            if higher_order
            else nullcontext(),
        ):
            prediction = self._predict_atoms(
                inputs, fields, request, comm_dict, topologies, mat_draws
            )
            values = prediction.values
            if fields.needs_reduction:
                values = fit_output_to_model_output_graph(
                    values,
                    definition,
                    prediction.graph,
                    coordinate_virial=prediction.coordinate_virial,
                    do_atomic_virial=fields.atom_virial,
                    create_graph=(self.training or has_grad_input) and not local_grad,
                    hvp_probes=hvp_probes,
                    hessian_layout=hessian_layout,
                    compute_virial=fields.virial,
                    spin_leaf=prediction.spin if fields.magnetic else None,
                    compute_force=fields.force,
                    node_capacity=prediction.node_capacity,
                    topologies=topologies,
                )
        if local_grad:
            return {name: value.detach() for name, value in values.items()}
        return values


class TorchModel(GraphModel, AtomicModelBinding):
    """Evaluate atomic models with autograd or fused inference operators."""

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
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            super().change_out_bias(*args, **kwargs)
        finally:
            # Recursive train() would overwrite a child's independent mode.
            for module, training in modes:
                module.training = training
                if training and isinstance(module, Module):
                    module._clear_inference_weights()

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
