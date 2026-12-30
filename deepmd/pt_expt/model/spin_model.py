# SPDX-License-Identifier: LGPL-3.0-or-later
from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import torch

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModelBase,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.dpmodel.spin import (
    Spin,
)
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.precision import (
    MatmulPrecisionPolicy,
)

from .coordinate_virial import (
    CoordinateVirial,
)
from .edge_transform_output import (
    fit_output_to_model_output_graph,
)
from .model import (
    BaseModel,
)

if TYPE_CHECKING:
    from .batch_graph import (
        SiteBatchGraph,
    )


@torch_module
class SpinModel(SpinModelBase):
    """Energy and derivatives on a graph of paired spin sites."""

    graph_exportable: ClassVar[bool] = True

    def __init__(self, backbone_model: torch.nn.Module, spin: Spin) -> None:
        """Initialize a spin wrapper around a compatible backbone."""
        if any(isinstance(module, DescrptDPA4) for module in backbone_model.modules()):
            raise ValueError("DPA4/SeZM spin models require a native spin model.")
        super().__init__(backbone_model=backbone_model, spin=spin)

    def __getattr__(self, name: str) -> Any:
        """Get attribute from the wrapped model.

        In torch.nn.Module, submodules are stored in _modules, not __dict__.
        Override the dpmodel version to use torch.nn.Module's __getattr__
        first (which checks _parameters, _buffers, _modules), then fall
        back to backbone_model delegation for arbitrary attributes.
        """
        try:
            return torch.nn.Module.__getattr__(self, name)
        except AttributeError:
            pass
        # backbone_model is in _modules, access via _modules directly
        # to avoid re-entering __getattr__
        modules = self.__dict__.get("_modules", {})
        backbone = modules.get("backbone_model")
        if backbone is not None:
            return getattr(backbone, name)
        raise AttributeError(name)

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
        from deepmd.pt_expt.execution.graph import (
            forward_graph,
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
        from deepmd.pt_expt.execution.graph import (
            internal_graph_output,
        )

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

    forward_common = call_common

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
    ) -> "SiteBatchGraph":
        """Search complete frames after displacing both endpoints of each pair."""
        from deepmd.dpmodel.neighbor.graph import (
            compact_nodes,
        )
        from deepmd.pt_expt.neighbor.graph_builder import (
            pad_frames,
        )

        from .batch_graph import (
            SiteBatchGraph,
        )
        from .spin_graph import (
            build_site_graph,
            wrap_site_centers,
        )

        # The graph keeps the Cartesian pullback for outer potentials.
        # Spin variations are bound once on the physical axis in the lower.
        spin = spin.reshape(*atype.shape, 3)
        if n_node is not None:
            spin, _ = pad_frames(spin, atype, n_node)
            coord, atype = pad_frames(coord, atype, n_node)
        batch = build_site_graph(
            coord,
            atype,
            spin,
            box,
            virtual_scale=self.virtual_scale_mask,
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
        if box is not None and self.atomic_model.uses_multihop_geometry():
            wrap_site_centers(batch.graph, box)
        if n_node is None:
            return batch
        graph, keep = compact_nodes(batch.graph, batch.atype >= 0)
        return SiteBatchGraph(graph, batch.atype[keep], None)

    def forward_common_lower_graph(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor | None,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_mask: torch.Tensor,
        *,
        spin: torch.Tensor,
        selection: NeighborSelection,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        comm_dict: dict[str, torch.Tensor] | None = None,
        n_global: torch.Tensor | None = None,
        request: frozenset[str] | None = None,
        hvp_probes: torch.Tensor | None = None,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        do_atomic_virial: bool = False,
        compute_virial: bool = True,
        topologies: dict[str, Any] | None = None,
        **geometry: Any,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a ranked site graph and return predictions on physical rows.

        Types and graph counts include both sites. Spins, atom parameters,
        Cartesian directions and communication plans refer to physical atoms.
        The edge vectors describe displaced sites. The selection retains
        physical image displacements at fixed spin for the cell derivative.
        Halo forces and virials remain on their physical halo rows.
        """
        from .make_model import (
            _coordinate_derivatives,
        )
        from .spin_graph import (
            project_site_geometry,
        )

        sites = NeighborGraph(
            n_node=n_node,
            n_local=n_local,
            n_global=None if n_global is None else 2 * n_global,
            edge_index=edge_index,
            edge_vec=edge_vec,
            edge_mask=edge_mask,
            selection=selection,
            **geometry,
        )
        index = self._site_index(sites, atype, spin, topologies)
        definition = self.atomic_output_def()
        second = hvp_probes is not None or hessian_layout is not None
        force, virial, atomic = _coordinate_derivatives(
            definition,
            request,
            second_derivatives=second,
            do_atomic_virial=do_atomic_virial,
            compute_virial=compute_virial,
        )
        if virial and selection.displacements is None:
            raise ValueError(
                "A virtual-site virial requires physical image displacements."
            )
        magnetic = request is None or "force_mag" in request
        if magnetic and not spin.requires_grad:
            spin = spin.detach().requires_grad_(True)
        physical_types = atype[index.real]
        offset = self.virtual_displacement(
            spin, physical_types, self.virtual_scale_mask
        )
        multihop = atomic and self.atomic_model.uses_multihop_geometry()
        graph, edge_centers = project_site_geometry(
            sites,
            index,
            offset,
            cartesian=force or virial,
            magnetic=spin.requires_grad,
            multihop_virial=multihop,
        )
        with (
            MatmulPrecisionPolicy(enable_tf32=False).projected("exact")
            if second
            else nullcontext()
        ):
            physical = self._physical_predictions(
                sites, index, atype, fparam, aparam, charge_spin, comm_dict
            )
            result = fit_output_to_model_output_graph(
                physical,
                definition,
                graph,
                coordinate_virial=CoordinateVirial(
                    graph.selection.centers, multihop, edge_centers=edge_centers
                )
                if atomic
                else None,
                do_atomic_virial=atomic,
                create_graph=self.training,
                hvp_probes=hvp_probes,
                hessian_layout=hessian_layout,
                compute_force=force,
                compute_virial=virial,
                spin_leaf=spin if magnetic else None,
                mask=physical.get("mask"),
                force_precision=edge_vec.dtype,
                node_capacity=spin.shape[0],
                n_local=graph.n_local,
            )
        result["mask_mag"] = self.magnetic_mask(physical_types)
        return result

    @classmethod
    def deserialize(cls, data: dict) -> "SpinModel":
        backbone_model_obj = BaseModel.deserialize(data["backbone_model"])
        spin = Spin.deserialize(data["spin"])
        return cls(
            backbone_model=backbone_model_obj,
            spin=spin,
        )
