# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual-site geometry and physical energy predictions."""

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import torch

from deepmd.dpmodel.conditions import (
    bind_model_conditions,
)
from deepmd.dpmodel.model.atomic_binding import (
    AtomicModelBinding,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModelBase,
)
from deepmd.dpmodel.neighbor.graph import (
    compact_nodes,
)
from deepmd.dpmodel.output_def import (
    OutputRequest,
)
from deepmd.execution.bindings.forward import (
    AtomicPrediction,
    GraphModel,
)
from deepmd.execution.geometry.batch import (
    SiteBatchGraph,
)
from deepmd.execution.geometry.spin import (
    build_site_graph,
    project_site_geometry,
)
from deepmd.execution.geometry.virial import (
    CoordinateVirial,
)
from deepmd.execution.neighbor.graph_builder import (
    pad_frames,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
    forward_graph,
    internal_graph_output,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.fx import (
    stop_gradient,
)

if TYPE_CHECKING:
    from deepmd.execution.runtime.communication import (
        RowExchange,
    )


class VirtualSiteEnergy(GraphModel, SpinModelBase, AtomicModelBinding):
    """Energy and derivatives on a graph of paired spin sites."""

    graph_exportable: ClassVar[bool] = True
    ragged_batches: ClassVar[bool] = False

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        *,
        n_node: torch.Tensor | None = None,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate physical frames with one spin vector per input atom."""
        nframes = atype.shape[0] if n_node is None else n_node.shape[0]
        fparam, charge_spin = bind_model_conditions(
            self.atomic_model,
            atype,
            nframes,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
        )
        return forward_graph(
            self,
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            spin=spin,
            charge_spin=charge_spin,
            n_node=n_node,
            request=request,
            do_atomic_virial=do_atomic_virial,
        )

    call = forward

    def call_common(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return internal model fields on the physical atom axis."""
        return internal_graph_output(
            self,
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            spin=spin,
            charge_spin=charge_spin,
            request=request,
            do_atomic_virial=do_atomic_virial,
        )

    def _input_type_cast(
        self,
        coord: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.dtype,
    ]:
        """Use the precision of the displaced sites as the input precision."""
        if spin is None:
            raise ValueError(
                "Virtual sites require spin vectors for the physical atoms."
            )
        offset_dtype = torch.promote_types(spin.dtype, self.virtual_scale_mask.dtype)
        site_dtype = torch.promote_types(coord.dtype, offset_dtype)
        # A site is displaced in input precision before the backbone
        # converts its endpoints. Rounding the owner first can change ties.
        coord = coord.to(site_dtype)
        _, box, fparam, aparam, charge_spin, _, _ = (
            self.backbone_model._input_type_cast(
                coord, box, fparam, aparam, charge_spin
            )
        )
        return (
            coord,
            box,
            fparam,
            aparam,
            charge_spin,
            spin.to(offset_dtype),
            site_dtype,
        )

    def _output_type_cast(
        self, model_ret: dict[str, torch.Tensor], input_prec: torch.dtype
    ) -> dict[str, torch.Tensor]:
        """Return both Cartesian and magnetic derivatives in site precision."""
        result = self.backbone_model._output_type_cast(model_ret, input_prec)
        if "energy_derv_r_mag" in result:
            result["energy_derv_r_mag"] = result["energy_derv_r_mag"].to(input_prec)
        return result

    def build_site_graph(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None,
        n_node: torch.Tensor | None,
        *,
        method: str = "auto",
        with_csr: bool = False,
    ) -> SiteBatchGraph:
        """Search complete frames after displacing both endpoints of each pair."""
        # The graph keeps the Cartesian pullback for outer potentials.
        # Spin variations are bound once on the physical axis in the lower.
        spin = spin.reshape(*atype.shape, 3)
        if n_node is not None:
            coord, atype, spin = pad_frames(coord, atype, n_node, spin)
        batch = build_site_graph(
            coord,
            atype,
            spin,
            box,
            virtual_scale=self.virtual_scale_mask,
            wrap_centers=self.atomic_model.uses_multihop_geometry(),
            rcut=self.atomic_model.get_rcut(),
            limit=self.atomic_model.get_nsel(),
            pair_excl=self.atomic_model.pair_excl,
            coord_dtype=env.GLOBAL_PT_FLOAT_PRECISION,
            edge_dtype=env.PRECISION_DICT.get(
                self.atomic_model.ranked_edge_precision()
            ),
            method=method,
            with_csr=with_csr,
        )
        if n_node is None:
            return batch
        graph, keep = compact_nodes(batch.graph, batch.atype >= 0)
        return SiteBatchGraph(graph, batch.atype[keep], None)

    def _predict_atoms(
        self,
        inputs: GraphInputs,
        fields: OutputRequest,
        request: frozenset[str] | None,
        comm_dict: "dict[str, torch.Tensor] | RowExchange | None",
        topologies: dict[str, Any] | None,
        mat_draws: tuple[torch.Tensor | None, ...] | None,
    ) -> AtomicPrediction:
        """Evaluate both sites and bind their derivatives to physical atoms.

        Types and graph counts include both sites. Spins, atom parameters,
        Cartesian directions and communication plans refer to physical atoms.
        Each physical image retains its displacement at fixed spin for the
        cell derivative. Halo responses remain on their physical halo rows.
        """
        if comm_dict is not None and not isinstance(comm_dict, dict):
            raise ValueError(
                "Virtual sites require a communication dictionary indexed by "
                "physical atoms."
            )
        graph, atype, spin, fparam, aparam, charge_spin = inputs
        # The public count is in physical atoms, whereas the backbone
        # evaluates two sites per physical atom. Its leaf bindings are local.
        sites = replace(
            graph, n_global=None if graph.n_global is None else 2 * graph.n_global
        )
        selection = sites.selection
        index = self._site_index(sites, atype, spin, topologies)
        assert spin is not None and selection is not None
        if fields.virial and selection.displacements is None:
            raise ValueError(
                "A virtual-site virial requires physical image displacements."
            )
        if fields.magnetic and not spin.requires_grad:
            spin = stop_gradient(spin).requires_grad_(True)
        physical_types = atype[index.real]
        offset = self.virtual_displacement(
            spin, physical_types, self.virtual_scale_mask
        )
        multihop = fields.atom_virial and self.atomic_model.uses_multihop_geometry()
        graph, edge_centers = project_site_geometry(
            sites,
            index,
            offset,
            cartesian=fields.spatial,
            magnetic=spin.requires_grad,
            multihop_virial=multihop,
        )
        physical = self._physical_predictions(
            sites,
            index,
            atype,
            fparam,
            aparam,
            charge_spin,
            comm_dict,
            mat_draws=mat_draws,
        )
        if request is None or "mask_mag" in request:
            physical["mask_mag"] = self.magnetic_mask(physical_types)
        projection = None
        if multihop:
            projection = CoordinateVirial(
                graph.selection.centers, True, edge_centers=edge_centers
            )
        return AtomicPrediction(physical, graph, spin.shape[0], spin, projection)
