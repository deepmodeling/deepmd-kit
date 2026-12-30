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
)

import array_api_compat

from deepmd.common import (
    get_hash,
)
from deepmd.config.output_bias import (
    normalize_preset_out_bias,
    remap_preset_out_bias,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_take_rows,
)
from deepmd.dpmodel.common import (
    NativeOP,
    get_xp_precision,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.edge_transform_output import (
    fit_output_to_model_output_graph,
)
from deepmd.dpmodel.model.make_model import (
    Model,
    restore_model_output,
)
from deepmd.dpmodel.model.spin_graph import (
    SiteIndex,
    build_site_graph,
    site_indices,
    site_selection,
    virtual_site_types,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    OutputVariableDef,
    translate_output,
)
from deepmd.dpmodel.spin import (
    Spin,
)

if TYPE_CHECKING:
    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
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


class SpinModelBase:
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

    output_kind = "ener"
    full_graph_head = False
    CONFIG_DERIVED_ARRAYS = ("spin_mask", "virtual_scale_mask")

    def __init__(
        self,
        backbone_model: BaseModel,
        spin: Spin,
    ) -> None:
        super().__init__()
        if not backbone_model.atomic_output_def().is_energy():
            raise ValueError("Virtual spin requires a differentiable scalar energy.")
        if backbone_model.atomic_model.has_long_range():
            raise NotImplementedError(
                "the virtual-atom spin scheme is not supported for a model with "
                "a long-range module"
            )
        self.backbone_model = backbone_model
        self.spin = spin
        # Virtual sites consume the backbone's finite neighbor slots.
        # Its statistics and vacuum reference use the same convention.
        dp_atomic_model = self.backbone_model.get_dp_atomic_model()
        if dp_atomic_model is not None:
            descriptor = getattr(dp_atomic_model, "descriptor", None)
            if descriptor is not None:
                descriptor.disable_graph_lower()
        self.ntypes_real = self.spin.ntypes_real
        # Both per-type tables follow from ``use_spin`` and ``virtual_scale``,
        # so they are rebuilt here rather than adopted from a checkpoint.
        self.virtual_scale_mask = self.spin.get_virtual_scale_mask()
        self.spin_mask = self.spin.get_spin_mask()

    @staticmethod
    def _to_xp(arr: Any, xp: Any, ref_arr: Any) -> Any:
        """Convert an array to the namespace and device of ``ref_arr``."""
        return xp_asarray_nodetach(
            xp,
            arr,
            device=array_api_compat.device(ref_arr),
        )

    @classmethod
    def _lookup_type_values(cls, values: Any, atype: Array, ref_arr: Array) -> Array:
        """Gather per-type values while mapping virtual atom types to zero.

        Negative atom types are padding placeholders, not Python-style indices
        from the end of the type table. Their spin scale and mask must remain
        zero until the backbone model applies its normal virtual-atom mask.
        """
        xp = array_api_compat.array_namespace(ref_arr)
        values = cls._to_xp(values, xp, ref_arr)
        real_atom = atype >= 0
        safe_atype = xp.where(real_atom, atype, xp.zeros_like(atype))
        gathered = values[safe_atype]
        return xp.where(real_atom, gathered, xp.zeros_like(gathered))

    @classmethod
    def virtual_displacement(
        cls, spin: Array, atype: Array, virtual_scale: Array
    ) -> Array:
        """Return the displacement of each site from its real atom in angstroms.

        The per-type scale includes the magnetic mask. Padding atoms have
        zero displacement both during neighbor search and inside the model.
        """
        scale = cls._lookup_type_values(virtual_scale, atype, spin)
        return spin * scale[..., None]

    def process_spin_input(
        self, coord: Array, atype: Array, spin: Array
    ) -> tuple[Array, Array]:
        """Return real sites followed by their displaced partners in each frame."""
        xp = array_api_compat.array_namespace(coord)
        shape = (*atype.shape, 3)
        coord = xp.reshape(coord, shape)
        spin = xp.reshape(spin, shape)
        offset = self.virtual_displacement(spin, atype, self.virtual_scale_mask)
        return (
            xp.concat((coord, coord + offset), axis=1),
            xp.concat((atype, virtual_site_types(atype, self.ntypes_real)), axis=1),
        )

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
        local = graph.n_local // 2 if graph.n_local is not None else None
        return site_indices(graph.n_node // 2, local, spin.shape[0])

    def _physical_predictions(
        self,
        sites: NeighborGraph,
        index: SiteIndex,
        atype: Array,
        fparam: Array | None,
        aparam: Array | None,
        charge_spin: Array | None,
        comm_dict: dict | None,
    ) -> dict[str, Array]:
        """Return real-site energies with both sites in their neighborhoods."""
        if comm_dict is not None:
            xp = array_api_compat.array_namespace(atype)
            pairs = xp.stack((index.real, index.virtual), axis=1)
            comm_dict = {**comm_dict, "site_index": pairs}
        values = self.atomic_model.forward_common_atomic_graph(
            sites,
            atype,
            fparam=fparam,
            aparam=index.site_parameters(aparam) if aparam is not None else None,
            charge_spin=charge_spin,
            comm_dict=comm_dict,
        )
        return {key: xp_take_rows(value, index.real) for key, value in values.items()}

    def magnetic_mask(self, atype: Array) -> Array:
        """Return magnetic activity independently of the signed site displacement."""
        active = self._lookup_type_values(self.spin_mask, atype, atype)
        return (active != 0)[..., None]

    @staticmethod
    def expand_aparam(aparam: Array, nloc: int) -> Array:
        """Expand the atom parameters for virtual atoms if necessary."""
        xp = array_api_compat.array_namespace(aparam)
        nframes, natom, numb_aparam = aparam.shape
        if natom == nloc:  # good
            pass
        elif natom < nloc:  # for spin with virtual atoms
            aparam = xp.concat(
                [
                    aparam,
                    xp.zeros(
                        [nframes, nloc - natom, numb_aparam],
                        dtype=aparam.dtype,
                        device=array_api_compat.device(aparam),
                    ),
                ],
                axis=1,
            )
        else:
            raise ValueError(
                f"get an input aparam with {aparam.shape[1]} inputs, ",
                f"which is larger than {nloc} atoms.",
            )
        return aparam

    def _spin_stat_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Supply site offsets to the descriptor while retaining physical labels."""
        row = _spin_bias_sample(sample)
        atype = row["atype"]
        xp = array_api_compat.array_namespace(atype)
        spin = xp.reshape(row["spin"], (*atype.shape, 3))
        row["site_offsets"] = self.virtual_displacement(
            spin, atype, self.virtual_scale_mask
        )
        if "aparam" in row:
            row["aparam"] = self.expand_aparam(row["aparam"], 2 * atype.shape[1])
        return row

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
        from deepmd.dpmodel.stats.samples import (
            map_stat_sampler,
        )

        if stat_file_path is not None:
            # Identical backbone types can have different site displacements.
            stat_file_path /= get_hash({"paired_sites": self.spin.serialize()})
        self.backbone_model.compute_or_load_stat(
            map_stat_sampler(sampled_func, self._spin_stat_sample),
            stat_file_path,
            preset_observed_type=preset_observed_type,
        )

    def adam_route_patterns(self) -> list[str]:
        """Prefix the backbone's AdamW patterns with its parameter path."""
        return [
            f"backbone_model.{p}" for p in self.backbone_model.adam_route_patterns()
        ]

    def adamw_route_patterns(self) -> list[str]:
        """Prefix the backbone's explicit AdamW override patterns with its parameter path."""
        return [
            f"backbone_model.{p}" for p in self.backbone_model.adamw_route_patterns()
        ]

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        tmap = self.backbone_model.get_type_map()
        ntypes = len(tmap) // 2  # ignore the virtual type
        return tmap[:ntypes]

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return len(self.get_type_map())

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference of the backbone fitting into its bias."""
        self.backbone_model.fold_vacuum_reference()

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.backbone_model.get_rcut()

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return self.backbone_model.get_dim_fparam()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return self.backbone_model.get_dim_aparam()

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.
        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.backbone_model.get_sel_type()

    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).
        If False, the shape is (nframes, nloc, ndim).
        """
        return self.backbone_model.is_aparam_nall()

    def model_output_type(self) -> list[str]:
        """Get the output type for the model."""
        return self.backbone_model.model_output_type()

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

    def get_model_def_script(self) -> str:
        """Get the model definition script."""
        return self.model_def_script

    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum neighbor distance."""
        return self.min_nbor_dist

    def get_nnei(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        # for C++ interface
        if not self.backbone_model.mixed_types():
            return self.backbone_model.get_nnei() // 2  # ignore the virtual selected
        else:
            return self.backbone_model.get_nnei()

    def get_nsel(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        if not self.backbone_model.mixed_types():
            return self.backbone_model.get_nsel() // 2  # ignore the virtual selected
        else:
            return self.backbone_model.get_nsel()

    @staticmethod
    def has_spin() -> bool:
        """Returns whether it has spin input and output."""
        return True

    def model_output_def(self) -> ModelOutputDef:
        """Get the output def for the model."""
        definition = self.backbone_model.atomic_output_def().copy()
        definition["energy"].magnetic = True
        return ModelOutputDef(definition)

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
        """Change the output bias of atomic model according to the input data and the pretrained model.

        Parameters
        ----------
        merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `np.ndarray`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        bias_adjust_mode : str
            The mode for changing output bias : ['change-by-statistic', 'set-by-statistic']
            'change-by-statistic' : perform predictions on labels of target dataset,
                    and do least square on the errors to obtain the target shift as bias.
            'set-by-statistic' : directly use the statistic output bias in the target dataset.
        preset_out_bias : dict, optional
            Preset on the public real-atom type map. It is normalized and
            extended with unassigned virtual types before forwarding. Omit
            to retain the model preset; an empty dict fits without fixing
            preset outputs. Non-finite stored cells covered by a checkpoint
            preset are recovered before residual fitting.
        """
        from deepmd.dpmodel.stats.samples import (
            map_stat_sampler,
        )

        preset_out_bias = remap_preset_out_bias(
            normalize_preset_out_bias(preset_out_bias, self.get_type_map()),
            list(range(self.get_ntypes())) + [-1] * self.get_ntypes(),
        )
        sampler = map_stat_sampler(
            merged if callable(merged) else lambda: merged, _spin_bias_sample
        )
        self.backbone_model.change_out_bias(
            self.atomic_model._make_wrapped_sampler(sampler),
            bias_adjust_mode=bias_adjust_mode,
            preset_out_bias=preset_out_bias,
            atomic_forward=self._predict_for_bias,
        )

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        type_map_with_spin = type_map + [item + "_spin" for item in type_map]
        self.backbone_model.change_type_map(
            type_map_with_spin, model_with_new_type_stat
        )

    def __getattr__(self, name: str) -> Any:
        """Get attribute from the wrapped model."""
        if "backbone_model" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.backbone_model, name)

    def get_dp_atomic_model(self) -> "DPAtomicModel | None":
        """Get the underlying DPAtomicModel by delegating to the backbone model."""
        return self.backbone_model.get_dp_atomic_model()

    def serialize(self) -> dict:
        return {
            "type": "spin_ener",
            "backbone_model": self.backbone_model.serialize(),
            "spin": self.spin.serialize(),
        }

    def _translate_eager_call(
        self,
        model_ret: dict[str, Array],
        atype: Array,
        do_atomic_virial: bool = False,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Translate predictions after collapsing site pairs to physical atoms."""
        return translate_output(
            self.model_output_def(),
            model_ret,
            self.output_kind,
            do_atomic_virial=do_atomic_virial,
            request=request,
        )

    def translated_output_def(self) -> dict[str, OutputVariableDef]:
        """Describe local energies and their Cartesian and magnetic derivatives."""
        return self.model_output_def().translated(self.output_kind)


class SpinModel(SpinModelBase, NativeOP):
    """NumPy energy predictions on paired spin sites."""

    call_lower_graph = Model.call_lower_graph

    @classmethod
    def deserialize(cls, data: dict) -> "SpinModel":
        data = data.copy()
        data.pop("type", None)
        backbone_model_obj = BaseModel.deserialize(data["backbone_model"])
        spin = Spin.deserialize(data["spin"])
        return cls(
            backbone_model=backbone_model_obj,
            spin=spin,
        )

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
    ) -> dict[str, Array]:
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
            mask=physical.get("mask"),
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
    ) -> dict[str, Array]:
        """Evaluate physical frames with a bounded search over paired sites."""
        xp = array_api_compat.array_namespace(coord)
        nf, nloc = atype.shape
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
        precision = self.atomic_model.ranked_edge_precision()
        edge_dtype = get_xp_precision(xp, precision) if precision is not None else None
        device = array_api_compat.device(atype)
        graph, types = build_site_graph(
            coord,
            atype,
            offset,
            self.ntypes_real,
            box=box,
            rcut=self.get_rcut(),
            limit=self.atomic_model.get_nsel(),
            pair_excl=self.atomic_model.pair_excl,
            coord_dtype=get_xp_precision(xp, "global"),
            edge_dtype=edge_dtype,
            candidates=candidates,
        )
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
        result = restore_model_output(
            result, self.model_output_def().get_data(), index, nf, nloc
        )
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
