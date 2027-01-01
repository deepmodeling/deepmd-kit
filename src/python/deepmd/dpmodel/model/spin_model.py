# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_take_rows,
    xp_type_indices,
)
from deepmd.dpmodel.atomic_model.geometry import (
    CandidateSearch,
    restore_model_output,
)
from deepmd.dpmodel.binding import (
    set_buffer,
    set_module,
)
from deepmd.dpmodel.computation import (
    FeatureOutputs,
    Neighborhood,
    RowExchange,
    SiteExchange,
)
from deepmd.dpmodel.conditions import (
    bind_model_conditions,
)
from deepmd.dpmodel.elements.output_bias import (
    project_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.dp_model import (
    ArrayModel,
    DPModelBase,
    _condition,
)
from deepmd.dpmodel.model.edge_transform_output import (
    fit_output_to_model_output_graph,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyOutput,
    MagneticEnergyOutput,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.dpmodel.neighbor.spin import (
    SiteIndex,
    build_site_graph,
    site_indices,
    site_selection,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.spin import (
    Spin,
    virtual_type_map,
)
from deepmd.dpmodel.stats import (
    get_hash,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
    map_stat_sampler,
)
from deepmd.structures import (
    AtomicFrames,
)

if TYPE_CHECKING:
    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

    from deepmd.dpmodel.atomic_model.base_atomic_model import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.descriptor.features import (
        TypeEmbedding,
    )


def _spin_bias_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Keep physical observations and give virtual bias columns zero weight."""
    row = sample.copy()
    for key in ("natoms", "real_natoms_vec"):
        if key in row:
            counts = row[key]
            xp = array_api_compat.array_namespace(counts)
            row[key] = xp.concat((counts, xp.zeros_like(counts[:, 2:])), axis=1)
    return row


class SpinModelBase(MagneticEnergyOutput, EnergyOutput, DPModelBase):
    r"""Physical state, site construction and output definitions for virtual spin.

    This model extends a backbone DP model to handle magnetic spin degrees of freedom.
    Virtual atoms are created at positions offset from real atoms by their spin vectors:

    .. math::
        \mathbf{r}_i^{\mathrm{virtual}} = \mathbf{r}_i^{\mathrm{real}} + s_i \cdot \boldsymbol{\sigma}_i,

    where :math:`s_i` is a scaling factor and :math:`\boldsymbol{\sigma}_i` is the spin vector.

    The model then computes interactions between real atoms, virtual atoms, and between
    real and virtual atoms, enabling the prediction of spin-dependent properties.

    A displacement of an atom moves both sites, while a spin variation
    moves only its virtual site. The physical and magnetic forces are

    .. math::
        \mathbf{F}_i = \mathbf{F}_i^{\mathrm{real}} + \mathbf{F}_i^{\mathrm{virtual}},
        \qquad \mathbf{F}_i^{\mathrm{mag}} = s_i \mathbf{F}_i^{\mathrm{virtual}}.
    """

    allows_full_neighbors = False

    def __init__(
        self,
        backbone_model: BaseModel,
        spin: Spin,
    ) -> None:
        if backbone_model.atomic_model.requires_full_neighbors():
            raise ValueError(
                "Full-neighborhood descriptors require a native spin model. "
                "Choose 'native:soc' or 'native:nonsoc' for spin.scheme. "
                "'deepspin' requires a bounded neighborhood."
            )
        if not backbone_model.atomic_output_def().is_energy():
            raise ValueError("Virtual spin requires a differentiable scalar energy.")
        if backbone_model.atomic_model.has_long_range():
            raise NotImplementedError(
                "the virtual-atom spin scheme is not supported for a model with "
                "a long-range module"
            )
        set_module(self, "backbone_model", backbone_model)
        # Virtual sites consume the backbone's finite neighbor slots.
        # Its statistics and vacuum reference use the same convention.
        learned = backbone_model.get_dp_atomic_model()
        if learned is not None:
            learned.descriptor.select_ranked_neighbors()
        self._set_spin(spin)

    def _set_spin(self, spin: Spin) -> None:
        """Bind activity and virtual displacement to the same physical types."""
        self.spin = spin
        self.ntypes_real = spin.ntypes_real
        # Both tables are derived from the configuration in physical type order.
        # They remain outside the persistent checkpoint buffers.
        set_buffer(
            self, "virtual_scale_mask", spin.get_virtual_scale_mask(), persistent=False
        )
        set_buffer(self, "spin_mask", spin.get_spin_mask(), persistent=False)

    @staticmethod
    def virtual_displacement(spin: Array, atype: Array, virtual_scale: Array) -> Array:
        """Return virtual-site displacements in Å for physical atom types.

        The per-type scale includes the magnetic mask. Negative IDs denote
        padding and have zero displacement independently of the spin value.
        """
        xp = array_api_compat.array_namespace(spin)
        values = xp_asarray_nodetach(
            xp, virtual_scale, device=array_api_compat.device(spin)
        )
        atype = xp_type_indices(atype)
        real = atype >= 0
        indices = xp.reshape(xp.where(real, atype, 0), (-1,))
        scale = xp.reshape(xp_take_rows(values, indices), atype.shape)
        moving = real & (scale != 0)
        return xp.where(moving[..., None], spin, xp.zeros_like(spin)) * scale[..., None]

    def _paired_sites(
        self,
        coord: Array,
        atype: Array,
        offset: Array,
        box: Array | None,
        candidates: ImageEdges | None = None,
        n_local: Array | None = None,
    ) -> tuple[NeighborGraph, Array]:
        xp = array_api_compat.array_namespace(coord)
        precision = self.atomic_model.ranked_edge_precision()
        edge_dtype = get_xp_precision(xp, precision) if precision is not None else None
        return build_site_graph(
            coord,
            atype,
            offset,
            self.ntypes_real,
            n_local=n_local,
            box=box,
            rcut=self.get_rcut(),
            limit=self.atomic_model.get_nsel(),
            pair_excl=self.atomic_model.pair_excl,
            coord_dtype=get_xp_precision(xp, "global"),
            edge_dtype=edge_dtype,
            candidates=candidates,
        )

    def site_offsets(self, frames: AtomicFrames) -> Array:
        """Return the physical-to-virtual displacements in Å on the input slots."""
        spin = _condition(frames, "spin")
        if spin is None:
            raise ValueError("Virtual sites require spin on the physical atoms")
        xp = array_api_compat.array_namespace(spin)
        if frames.positions.ndim == 2 and spin.ndim == 3 and spin.shape[0] == 1:
            spin = spin[0]
        offset = self.virtual_displacement(
            spin, frames.atom_types, self.virtual_scale_mask
        )
        return xp.broadcast_to(offset, frames.positions.shape)

    def _select_neighborhood(self) -> Neighborhood:
        def neighborhood(
            frames: AtomicFrames, *, candidates: CandidateSearch | None = None
        ) -> tuple[NeighborGraph, Array, Array]:
            # Cartesian strain acts on the physical positions and cell before
            # adding the unstrained magnetic displacement of each partner.
            types = frames.atom_types
            xp = array_api_compat.array_namespace(types)
            offset = self.site_offsets(frames)
            cell = frames.cell if frames.pbc else None
            positions = frames.positions
            images = n_local = None
            if candidates is not None:
                positions = xp.astype(
                    positions, xp.result_type(positions, offset), copy=False
                )
                if cell is not None:
                    cell = xp.astype(cell, positions.dtype, copy=False)
                images = candidates.images(positions, types, cell)
                positions = images.centers
                if candidates.owned is not None:
                    n_local = xp.full(
                        (1,),
                        candidates.owned,
                        dtype=xp.int64,
                        device=array_api_compat.device(types),
                    )
            graph, sites = self._paired_sites(
                positions, types, offset, cell, images, n_local
            )
            if candidates is not None and candidates.first_atom_type is not None:
                graph.selection = replace(
                    graph.selection, first_atom_type=candidates.first_atom_type
                )
            slots = xp.arange(
                array_api_compat.size(types),
                dtype=xp.int64,
                device=array_api_compat.device(types),
            )
            return graph, sites, slots

        return neighborhood

    def _virial_geometry(
        self, frames: AtomicFrames, graph: NeighborGraph, index: Array
    ) -> tuple[NeighborGraph, Array | None, Array | None]:
        """Associate both sites with their parent and hold their offsets fixed."""
        sites = self._site_rows(graph, index.shape[0])
        physical = sites.physical_graph(graph)
        if not self.atomic_model.uses_multihop_geometry():
            return physical, None, None
        xp = array_api_compat.array_namespace(index)
        delta = self.virtual_displacement(
            frames.conditions["spin"].values, frames.atom_types, self.virtual_scale_mask
        )
        delta = xp.reshape(delta, (-1, 3))
        virtual = xp_take_rows(graph.selection.centers, sites.virtual)
        # A wrapped virtual center can lie in a different image from its parent.
        if frames.pbc:
            virtual = normalize_coord(
                xp.reshape(virtual, frames.positions.shape), frames.cell
            )
            virtual = xp.reshape(virtual, (-1, 3))
        centers = sites.pack(physical.selection.centers, virtual - delta)
        edge_centers = xp_take_rows(centers, graph.edge_index[1])
        return physical, physical.selection.centers, edge_centers

    def _site_outputs(
        self,
        graph: NeighborGraph,
        nodes: Array,
        *,
        fparam: Array | None,
        aparam: Array | None,
        charge_spin: Array | None,
        spin: Array | None,
        topologies: dict[str, Any] | None,
        feature_outputs: FeatureOutputs | None,
        exchange: RowExchange | None,
        mat_draws: tuple[Array | None, ...] | None,
    ) -> tuple[dict[str, Array], Array]:
        """Only the physical member of each pair contributes a site energy."""
        index = self._site_index(graph, nodes, spin, topologies)
        sites = replace(graph, selection=site_selection(graph))
        physical = self._physical_predictions(
            sites,
            index,
            nodes,
            fparam,
            aparam,
            charge_spin,
            exchange,
            mat_draws=mat_draws,
        )
        return physical, graph.n_node // 2

    def _site_index(
        self,
        graph: NeighborGraph,
        atype: Array,
        spin: Array | None,
        topologies: dict[str, Any] | None,
    ) -> SiteIndex:
        """Validate a ranked site graph and identify its physical owners."""
        if spin is None or atype.shape[0] != 2 * spin.shape[0]:
            raise ValueError(
                "Each physical spin requires one real and one virtual site."
            )
        selection = graph.selection
        if selection is None or selection.limit != self.backbone_model.get_nsel():
            raise ValueError(
                "Virtual sites require the backbone's ranked neighborhood."
            )
        if topologies:
            raise ValueError("Virtual sites do not support long-range topologies.")
        return self._site_rows(graph, spin.shape[0])

    @staticmethod
    def _site_rows(graph: NeighborGraph, count: int) -> SiteIndex:
        """Owned and halo blocks each place real sites before virtual sites."""
        local = graph.n_local // 2 if graph.n_local is not None else None
        return site_indices(graph.n_node // 2, local, count)

    def _physical_predictions(
        self,
        sites: NeighborGraph,
        index: SiteIndex,
        atype: Array,
        fparam: Array | None,
        aparam: Array | None,
        charge_spin: Array | None,
        comm_dict: dict | RowExchange | None,
        *,
        mat_draws: tuple[Array | None, ...] | None = None,
    ) -> dict[str, Array]:
        """Return real-site energies with both sites in their neighborhoods."""
        if comm_dict is not None:
            xp = array_api_compat.array_namespace(atype)
            pairs = xp.stack((index.real, index.virtual), axis=1)
            comm_dict = SiteExchange(comm_dict, pairs)
        values = self.atomic_model(
            sites,
            atype,
            fparam=fparam,
            aparam=index.site_parameters(aparam) if aparam is not None else None,
            charge_spin=charge_spin,
            comm_dict=comm_dict,
            mat_draws=mat_draws,
        )
        return {key: xp_take_rows(value, index.real) for key, value in values.items()}

    @staticmethod
    def expand_aparam(aparam: Array, nloc: int) -> Array:
        """Pad atom parameters to the target number of sites in a statistics sample."""
        nframes, natom, width = aparam.shape
        if natom == nloc:
            return aparam
        if natom > nloc:
            raise ValueError(
                f"Expected at most {nloc} site rows in aparam, got {natom}."
            )
        xp = array_api_compat.array_namespace(aparam)
        padding = xp.zeros(
            (nframes, nloc - natom, width),
            dtype=aparam.dtype,
            device=array_api_compat.device(aparam),
        )
        return xp.concat((aparam, padding), axis=1)

    def _fitting_stat_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Include a zero parameter row per virtual site and omit both padding rows."""
        if "aparam" not in sample:
            return sample
        atype = sample["atype"]
        xp = array_api_compat.array_namespace(atype)
        aparam = sample["aparam"]
        if aparam.ndim == 2:
            aparam = xp.reshape(aparam, (*atype.shape, -1))
        real = atype >= 0
        return {
            **sample,
            "aparam": self.expand_aparam(aparam, 2 * atype.shape[1]),
            "aparam_mask": xp.concat((real, real), axis=1),
        }

    def _spin_stat_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Supply site offsets to the descriptor while retaining physical labels."""
        row = _spin_bias_sample(self._fitting_stat_sample(sample))
        atype = row["atype"]
        xp = array_api_compat.array_namespace(atype)
        spin = xp.reshape(row["spin"], (*atype.shape, 3))
        row["ntypes_real"] = self.ntypes_real
        row["site_offsets"] = self.virtual_displacement(
            spin, atype, self.virtual_scale_mask
        )
        return row

    def fitting_stat_sampler(
        self, sampled_func: Callable[[], list[dict]] | list[dict]
    ) -> StatSampler:
        """Expose the paired fitting sites without constructing descriptor geometry."""
        return super().fitting_stat_sampler(
            map_stat_sampler(sampled_func, self._fitting_stat_sample)
        )

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict[str, Any]]],
        stat_file_path: Any | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute or load the statistics parameters of the model.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        stat_file_path
            The dictionary of paths to the statistics files.
        preset_observed_type
            The preset observed types.
        """
        if stat_file_path is not None:
            # Identical backbone types can have different site displacements.
            stat_file_path /= get_hash({"paired_sites": self.spin.serialize()})
        self.backbone_model.compute_or_load_stat(
            map_stat_sampler(sampled_func, self._spin_stat_sample),
            stat_file_path,
            preset_observed_type=preset_observed_type,
        )

    @property
    def atomic_model(self) -> "BaseAtomicModel":
        """Read the registered atomic terms without binding a second copy."""
        return self.backbone_model.atomic_model

    def type_embeddings(self) -> dict[str, "TypeEmbedding"]:
        """Identify the virtual partner of each real element before any padding row."""
        virtual = tuple(range(self.ntypes_real, 2 * self.ntypes_real))
        return {
            path: table._replace(virtual_rows=virtual)
            for path, table in self.backbone_model.type_embeddings().items()
        }

    def get_type_map(self) -> list[str]:
        """Return the elements of the physical sites in input order."""
        return self.backbone_model.get_type_map()[: self.ntypes_real]

    def model_output_type(self) -> list[str]:
        """List the fitted quantities and the backbone's atomic mask."""
        return self.backbone_model.model_output_type()

    def get_observed_type_list(self) -> list[str]:
        """Return observed physical elements, excluding their virtual sites."""
        observed = self.backbone_model.get_observed_type_list()
        return [name for name in self.get_type_map() if name in observed]

    def fold_vacuum_reference(self) -> None:
        """Fold the reference in the precision of the backbone implementation."""
        self.backbone_model.fold_vacuum_reference()

    @property
    def model_def_script(self) -> str:
        """Model definition shared by the wrapper and its backbone."""
        return self.backbone_model.get_model_def_script()

    @model_def_script.setter
    def model_def_script(self, value: str) -> None:
        self.backbone_model.model_def_script = value

    @property
    def min_nbor_dist(self) -> float | None:
        """Minimum neighbor distance used for compression by the backbone."""
        return self.backbone_model.get_min_nbor_dist()

    @min_nbor_dist.setter
    def min_nbor_dist(self, value: float | None) -> None:
        self.backbone_model.min_nbor_dist = value

    def get_nsel(self) -> int:
        """Return the physical slot count for a paired-site table."""
        count = self.backbone_model.get_nsel()
        return count if self.mixed_types() else count // 2

    def _predict_for_bias(
        self, coord: Array, atype: Array, **inputs: Array | None
    ) -> dict[str, Array]:
        """Evaluate the same site pairs as inference without taking derivatives."""
        result = self(coord, atype, request=frozenset({"atom_energy"}), **inputs)
        return {"energy": result["atom_energy"], "mask": result["mask"]}

    def change_out_bias(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        bias_adjust_mode: str = "change-by-statistic",
        preset_out_bias: dict | None = None,
    ) -> None:
        """Fit energy offsets in physical type order.

        Follow :meth:`~deepmd.dpmodel.atomic_model.base_atomic_model.BaseAtomicModel.change_out_bias`
        for label or residual fitting. Virtual columns are unassigned and
        have zero weight. Omit preset_out_bias to retain model presets or
        pass an empty dictionary to fit all outputs. Before residual fitting,
        recover only nonfinite cells covered by the checkpoint preset.
        """
        preset_out_bias = project_preset_out_bias(
            preset_out_bias, self.get_type_map(), self.backbone_model.get_type_map()
        )
        sampler = map_stat_sampler(merged, _spin_bias_sample)
        self.backbone_model.change_out_bias(
            self.atomic_model.prepare_stat_sampler(sampler),
            bias_adjust_mode=bias_adjust_mode,
            preset_out_bias=preset_out_bias,
            atomic_forward=self._predict_for_bias,
        )

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Remap physical and virtual sites together with their spin properties.

        Additional elements require a target model that defines their
        magnetic activity and virtual displacement.
        """
        source = self.get_type_map()
        indices = source_rows_for_target_types(source, type_map)
        extended = any(index < 0 for index in indices)
        rows = [(self.spin, index) for index in indices]
        if extended:
            if model_with_new_type_stat is None:
                raise ValueError("New elements require a target spin model.")
            donor = model_with_new_type_stat
            names = donor.get_type_map()
            for i, old in enumerate(indices):
                if old < 0:
                    rows[i] = (donor.spin, names.index(type_map[i]))
        spin = Spin(
            [bool(owner.use_spin[i]) for owner, i in rows],
            [float(owner.get_virtual_scale()[i]) for owner, i in rows],
        )
        site_types = virtual_type_map(type_map)
        self.backbone_model.change_type_map(site_types, model_with_new_type_stat)
        if extended:
            self._extend_site_exclusions(spin, indices)
        self._set_spin(spin)

    def _extend_site_exclusions(self, spin: Spin, indices: list[int]) -> None:
        """Regenerate virtual-site masks over the complete target element set.

        A row permutation retains only pairs between known types. Generated
        pairs place the nonmagnetic placeholder first. Replace those rows
        with the target spin convention and keep each component's other
        exclusions in its remapped order.
        """
        inherited = {
            i + spin.ntypes_real
            for i, old in enumerate(indices)
            if old >= 0 and not self.spin.use_spin[old]
        }
        placeholders = [(i, j) for i, j in spin.get_pair_exclude_types()]

        def pairs(rows: list[tuple[int, int]]) -> list[tuple[int, int]]:
            return [*placeholders, *(row for row in rows if row[0] not in inherited)]

        atomic = self.atomic_model
        atomic.reinit_atom_exclude(
            spin.get_atom_exclude_types(atomic.atom_exclude_types)
        )
        atomic.reinit_pair_exclude(pairs(atomic.get_pair_exclude_types()))
        for leaf in self.get_descriptor().iter_leaf_descriptors():
            for block in leaf._environment_blocks():
                block.reinit_exclude(pairs(block.exclude_types))

    def serialize(self) -> dict:
        return {
            "type": "spin_ener",
            "backbone_model": self.backbone_model.serialize(),
            "spin": self.spin.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        """Restore the backbone and the virtual-site geometry together."""
        return cls(
            backbone_model=cls._registry_owner.deserialize(data["backbone_model"]),
            spin=Spin.deserialize(data["spin"]),
        )


@BaseModel.register("spin_ener")
class SpinModel(SpinModelBase, ArrayModel):
    """NumPy energy predictions on paired spin sites."""

    def forward_common_atomic_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        topologies: dict[str, Any] | None = None,
        *,
        embedding_output: str | None = None,
    ) -> dict[str, Array | None]:
        """Evaluate selected sites and reduce physical energies over owned atoms.

        The graph, its counts and types describe sites. Spins, atom
        parameters and all per-atom outputs use the physical atom axis.
        """
        if embedding_output is not None:
            raise ValueError("Virtual sites do not provide embedding outputs.")
        index = self._site_index(graph, atype, spin, topologies)
        sites = replace(graph, selection=site_selection(graph))
        physical = self._physical_predictions(
            sites, index, atype, fparam, aparam, charge_spin, comm_dict
        )
        result = fit_output_to_model_output_graph(
            physical,
            self.atomic_output_def(),
            index.physical_graph(graph),
        )
        result["mask_mag"] = self.magnetic_mask(xp_take_rows(atype, index.real))
        return result

    def call_common(
        self,
        coord: Array,
        atype: Array,
        spin: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        *,
        neighbor_list: "NewPrimitiveNeighborList | None" = None,
    ) -> dict[str, Array | None]:
        """Evaluate physical frames with a bounded search over paired sites."""
        xp = array_api_compat.array_namespace(coord)
        nf, nloc = atype.shape
        fparam, charge_spin = bind_model_conditions(
            self.atomic_model,
            atype,
            nf,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
        )
        spin = xp.reshape(spin, (nf, nloc, 3))
        offset = self.virtual_displacement(spin, atype, self.virtual_scale_mask)
        # Rounding an owner before adding its displacement can change ties.
        coord = xp.astype(coord, xp.result_type(coord, offset), copy=False)
        _, box, fparam, aparam, charge_spin, _, input_prec = (
            self.backbone_model._input_type_cast(
                coord, box, fparam, aparam, charge_spin
            )
        )
        candidates = None
        if neighbor_list is not None:
            from deepmd.dpmodel.neighbor.graph.ase_builder import (
                ase_image_edges,
            )

            candidates = ase_image_edges(
                neighbor_list,
                coord,
                atype,
                box,
                self.get_rcut(),
                displacement=offset,
            )
            coord = candidates.centers
        graph, types = self._paired_sites(coord, atype, offset, box, candidates)
        device = array_api_compat.device(atype)
        if aparam is not None:
            aparam = xp.reshape(aparam, (nf * nloc, self.get_dim_aparam()))
        result = self.forward_common_atomic_graph(
            graph,
            types,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=xp.reshape(spin, (-1, 3)),
        )
        index = xp.arange(nf * nloc, dtype=xp.int64, device=device)
        result = restore_model_output(result, self.model_output_def(), index, nf, nloc)
        return self.backbone_model._output_type_cast(result, input_prec)

    def call(
        self,
        coord: Array,
        atype: Array,
        spin: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        *,
        neighbor_list: "NewPrimitiveNeighborList | None" = None,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Return physical energies and masks in the input atom order.

        Coordinates and spins have shape (nf, nloc, 3) or (nf, 3 * nloc).
        Negative types mark padding. An optional ASE search supplies the
        physical images needed by the displaced sites.
        """
        model_ret = self.call_common(
            coord,
            atype,
            spin,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            neighbor_list=neighbor_list,
        )
        return self._translate_eager_call(
            model_ret, atype, do_atomic_virial=do_atomic_virial, request=request
        )
