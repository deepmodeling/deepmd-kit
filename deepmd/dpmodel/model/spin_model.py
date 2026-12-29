# SPDX-License-Identifier: LGPL-3.0-or-later
import functools
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat

from deepmd.config.output_bias import (
    normalize_preset_out_bias,
    remap_preset_out_bias,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_asarray_nodetach,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
    format_nlist,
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
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )

_NATOMS_VEC_KEYS = ("natoms", "real_natoms_vec")
_SPIN_STAT_RESERVED_KEYS = frozenset(
    {"coord", "atype", "spin", "natoms", "real_natoms_vec", "aparam"}
)


def _expand_natoms_vec_for_virtual_spin(natoms: Array) -> Array:
    """Expand a DeePMD natoms vector for the virtual-atom spin layout.

    The leading two entries count local and extended atoms; they are doubled
    to reflect real/virtual atom pairs. Per-type counts are duplicated so that
    virtual spin slots inherit the population of their real counterparts.

    Parameters
    ----------
    natoms : Array
        Natoms vector with shape ``(nframes, ntypes_real + 2)``.

    Returns
    -------
    Array
        Expanded vector with shape ``(nframes, 2 * ntypes_real + 2)``.
    """
    xp = array_api_compat.array_namespace(natoms)
    return xp.concat(
        [2 * natoms[:, :2], natoms[:, 2:], natoms[:, 2:]],
        axis=-1,
    )


def _pack_spin_stat_sample(
    spin_model: "SpinModel",
    sample: dict[str, Any],
) -> dict[str, Any]:
    """Transform one statistics sample into the virtual-atom spin layout."""
    coord_updated, atype_updated, _ = spin_model.process_spin_input(
        sample["coord"], sample["atype"], sample["spin"]
    )
    packed: dict[str, Any] = {
        "coord": coord_updated,
        "atype": atype_updated,
    }
    if "aparam" in sample:
        packed["aparam"] = spin_model.expand_aparam(
            sample["aparam"], atype_updated.shape[1]
        )
    for key in _NATOMS_VEC_KEYS:
        if key in sample:
            packed[key] = _expand_natoms_vec_for_virtual_spin(sample[key])
    for key, value in sample.items():
        if key not in _SPIN_STAT_RESERVED_KEYS:
            packed[key] = value
    return packed


class SpinModel(NativeOP):
    r"""A spin model wrapper, with spin input preprocess and output split.

    This model extends a backbone DP model to handle magnetic spin degrees of freedom.
    Virtual atoms are created at positions offset from real atoms by their spin vectors:

    .. math::
        \mathbf{r}_i^{\mathrm{virtual}} = \mathbf{r}_i^{\mathrm{real}} + s_i \cdot \boldsymbol{\sigma}_i,

    where :math:`s_i` is a scaling factor and :math:`\boldsymbol{\sigma}_i` is the spin vector.

    The model then computes interactions between real atoms, virtual atoms, and between
    real and virtual atoms, enabling the prediction of spin-dependent properties.

    The output forces on virtual atoms are converted to magnetic torques:

    .. math::
        \boldsymbol{\tau}_i = \mathbf{F}_i^{\mathrm{virtual}} \times \boldsymbol{\sigma}_i.
    """

    output_kind = "ener"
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
        # Spin graph-lower unsupported: carry-all routing diverges on
        # sel-binding spin systems and spin export trips inductor scatter
        # codegen. Re-derived structurally here so it survives both
        # construction and serialize/deserialize round trips (the flag is
        # not part of the serialized schema).
        dp_atomic_model = self.backbone_model.get_dp_atomic_model()
        if dp_atomic_model is not None:
            descriptor = getattr(dp_atomic_model, "descriptor", None)
            if descriptor is not None:
                # No-op on descriptors without a graph lower (BaseDescriptor
                # concrete default).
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
    ) -> tuple[Array, Array, Array]:
        """Generate virtual coordinates and types, concat into the input.

        Returns
        -------
        coord_spin : Array
            Concatenated coordinates with shape (nframes, 2*nloc, 3).
        atype_spin : Array
            Concatenated atom types with shape (nframes, 2*nloc).
        coord_corr : Array
            Coordinate correction for virial with shape (nframes, 2*nloc, 3).
        """
        xp = array_api_compat.array_namespace(coord)
        shape = (*atype.shape, 3)
        coord = xp.reshape(coord, shape)
        spin = xp.reshape(spin, shape)
        virtual_atype = xp.where(atype >= 0, atype + self.ntypes_real, atype)
        atype_spin = xp.concat([atype, virtual_atype], axis=-1)
        spin_dist = self.virtual_displacement(spin, atype, self.virtual_scale_mask)
        virtual_coord = coord + spin_dist
        coord_spin = xp.concat([coord, virtual_coord], axis=-2)
        # for spin virial correction
        coord_corr = xp.concat(
            [
                xp.zeros(
                    coord.shape,
                    dtype=coord.dtype,
                    device=array_api_compat.device(coord),
                ),
                -spin_dist,
            ],
            axis=-2,
        )
        return coord_spin, atype_spin, coord_corr

    def process_spin_input_lower(
        self,
        extended_coord: Array,
        extended_atype: Array,
        extended_spin: Array,
        nlist: Array,
        mapping: Array | None = None,
    ) -> tuple[Array, Array, Array, Array | None, Array]:
        """
        Add `extended_spin` into `extended_coord` to generate virtual atoms, and extend `nlist` and `mapping`.

        Returns
        -------
        extended_coord_updated : Array
            Updated coordinates with virtual atoms, shape (nframes, 2*nall, 3).
        extended_atype_updated : Array
            Updated atom types with virtual atoms, shape (nframes, 2*nall).
        nlist_updated : Array
            Updated neighbor list including virtual atoms.
        mapping_updated : Array or None
            Updated mapping indices, or None if input mapping is None.
        extended_coord_corr : Array
            Coordinate correction for virial with shape (nframes, 2*nall, 3).

        Notes
        -----
        The final `extended_coord_updated` with shape [nframes, nall + nall, 3] has the following order:
        - [:, :nloc]: original nloc real atoms.
        - [:, nloc: nloc + nloc]: virtual atoms corresponding to nloc real atoms.
        - [:, nloc + nloc: nloc + nall]: ghost real atoms.
        - [:, nloc + nall: nall + nall]: virtual atoms corresponding to ghost real atoms.
        """
        xp = array_api_compat.array_namespace(extended_coord)
        nloc = nlist.shape[1]
        extended_spin_dist = self.virtual_displacement(
            extended_spin, extended_atype, self.virtual_scale_mask
        )
        virtual_extended_coord = extended_coord + extended_spin_dist
        virtual_extended_atype = xp.where(
            extended_atype >= 0,
            extended_atype + self.ntypes_real,
            extended_atype,
        )
        extended_coord_updated = self.concat_switch_virtual(
            extended_coord, virtual_extended_coord, nloc
        )
        # for spin virial correction
        extended_coord_corr = self.concat_switch_virtual(
            xp.zeros(
                extended_coord.shape,
                dtype=extended_coord.dtype,
                device=array_api_compat.device(extended_coord),
            ),
            -extended_spin_dist,
            nloc,
        )
        extended_atype_updated = self.concat_switch_virtual(
            extended_atype, virtual_extended_atype, nloc
        )
        if mapping is not None:
            # Each extended site has one owner. Bind both axes before slicing
            # so the exported virtual sites share the atom types' symbolic sizes.
            mapping = xp.reshape(mapping, extended_atype.shape)
            virtual_mapping = mapping + nloc
            mapping_updated = self.concat_switch_virtual(mapping, virtual_mapping, nloc)
        else:
            mapping_updated = None
        # The dense builder selects sites by distance before pair exclusions.
        # Excluded sites leave empty slots without admitting farther neighbors.
        nlist_updated = format_nlist(
            extended_coord_updated,
            self.extend_nlist(extended_atype, nlist),
            sum(self.backbone_model.get_sel()),
            self.get_rcut(),
            extra_nlist_sort=True,
        )
        atomic = getattr(self.backbone_model, "atomic_model", self.backbone_model)
        nlist_updated = apply_pair_exclusion_nlist(
            nlist_updated, extended_atype_updated, atomic.pair_excl
        )
        return (
            extended_coord_updated,
            extended_atype_updated,
            nlist_updated,
            mapping_updated,
            extended_coord_corr,
        )

    def process_spin_output(
        self,
        atype: Array,
        out_tensor: Array,
        add_mag: bool = True,
        virtual_scale: bool = True,
    ) -> tuple[Array, Array]:
        """Split the output both real and virtual atoms, and scale the latter."""
        xp = array_api_compat.array_namespace(out_tensor)
        nframes, nloc_double = out_tensor.shape[:2]
        nloc = nloc_double // 2
        if virtual_scale:
            mask = self._to_xp(self.virtual_scale_mask, xp, out_tensor)
        else:
            # spin_mask is integral; it multiplies out_mag below, and the array
            # API does not promote across kinds.
            mask = xp.astype(
                self._to_xp(self.spin_mask, xp, out_tensor), out_tensor.dtype
            )
        atomic_mask = xp.reshape(
            self._lookup_type_values(mask, atype, out_tensor),
            (nframes, nloc, 1),
        )
        # Trailing ellipsis: the array API does not specify numpy's implicit
        # expansion of a partial multi-axis index.
        out_real, out_mag = out_tensor[:, :nloc, ...], out_tensor[:, nloc:, ...]
        if add_mag:
            out_real = out_real + out_mag
        out_mag = xp.reshape(
            xp.reshape(out_mag, (nframes, nloc, -1)) * atomic_mask,
            out_mag.shape,
        )
        return out_real, out_mag, atomic_mask > 0.0

    def process_spin_output_lower(
        self,
        extended_atype: Array,
        extended_out_tensor: Array,
        nloc: int,
        add_mag: bool = True,
        virtual_scale: bool = True,
    ) -> tuple[Array, Array]:
        """Split the extended output of both real and virtual atoms with switch, and scale the latter."""
        xp = array_api_compat.array_namespace(extended_out_tensor)
        nframes, nall_double = extended_out_tensor.shape[:2]
        nall = nall_double // 2
        if virtual_scale:
            mask = self._to_xp(self.virtual_scale_mask, xp, extended_out_tensor)
        else:
            # spin_mask is integral; it multiplies extended_out_mag below, and
            # the array API does not promote across kinds.
            mask = xp.astype(
                self._to_xp(self.spin_mask, xp, extended_out_tensor),
                extended_out_tensor.dtype,
            )
        atomic_mask = xp.reshape(
            self._lookup_type_values(mask, extended_atype, extended_out_tensor),
            (nframes, nall, 1),
        )
        extended_out_real, extended_out_mag = self.split_virtual(
            extended_out_tensor, nloc
        )
        if add_mag:
            extended_out_real = extended_out_real + extended_out_mag
        extended_out_mag = xp.reshape(
            xp.reshape(extended_out_mag, (nframes, nall, -1)) * atomic_mask,
            extended_out_mag.shape,
        )
        return extended_out_real, extended_out_mag, atomic_mask > 0.0

    @staticmethod
    def extend_nlist(extended_atype: Array, nlist: Array) -> Array:
        """Expand real-image candidates in the order of the paired site layout."""
        xp = array_api_compat.array_namespace(nlist)
        nframes, nloc, _ = nlist.shape
        nall = extended_atype.shape[1]
        # Local virtual sites precede the real ghosts. Virtual ghosts
        # follow all real ghosts, with the same order within each block.
        real = xp.where(nlist < nloc, nlist, nlist + nloc)
        virtual = xp.where(nlist < nloc, nlist + nloc, nlist + nall)
        virtual = xp.where(nlist >= 0, virtual, xp.full_like(nlist, -1))
        centers = xp.arange(
            nloc, dtype=nlist.dtype, device=array_api_compat.device(nlist)
        )
        centers = xp.broadcast_to(centers[None, :, None], (nframes, nloc, 1))
        # Both centers see the same sites except for themselves. Order
        # candidates by site index before the stable distance sort, so a
        # tied partner has the same priority as in an explicit site search.
        sites = xp.sort(
            xp.concat([real, virtual, centers, centers + nloc], axis=-1), axis=-1
        )
        empty = xp.full_like(sites, -1)
        return xp.concat(
            [
                xp.where(sites == centers, empty, sites),
                xp.where(sites == centers + nloc, empty, sites),
            ],
            axis=1,
        )

    @staticmethod
    def split_virtual(tensor: Array, nloc: int) -> tuple[Array, Array]:
        """Restore real and virtual outputs in their original local-then-ghost order."""
        xp = array_api_compat.array_namespace(tensor)
        nall = tensor.shape[1] // 2
        real = xp.concat(
            (tensor[:, :nloc, ...], tensor[:, 2 * nloc : nloc + nall, ...]), axis=1
        )
        virtual = xp.concat(
            (tensor[:, nloc : 2 * nloc, ...], tensor[:, nloc + nall :, ...]), axis=1
        )
        return real, virtual

    @staticmethod
    def concat_switch_virtual(
        extended_tensor: Array, extended_tensor_virtual: Array, nloc: int
    ) -> Array:
        xp = array_api_compat.array_namespace(extended_tensor)
        return xp.concat(
            [
                extended_tensor[:, :nloc],
                extended_tensor_virtual[:, :nloc],
                extended_tensor[:, nloc:],
                extended_tensor_virtual[:, nloc:],
            ],
            axis=1,
        )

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

        self.backbone_model.compute_or_load_stat(
            map_stat_sampler(
                sampled_func, functools.partial(_pack_spin_stat_sample, self)
            ),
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

    def get_model_def_script(self) -> str:
        """Get the model definition script."""
        return self.backbone_model.get_model_def_script()

    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum neighbor distance."""
        return self.backbone_model.get_min_nbor_dist()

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

    def _get_spin_sampled_func(
        self, sampled_func: Callable[[], list[dict]]
    ) -> Callable[[], list[dict]]:
        """Get a spin-aware sampled function that transforms spin data for the backbone model.

        Parameters
        ----------
        sampled_func
            A callable that returns a list of data dicts containing 'coord', 'atype', 'spin', etc.

        Returns
        -------
        Callable
            A cached callable that returns spin-preprocessed data dicts.
        """
        from deepmd.dpmodel.stats.samples import (
            map_stat_sampler,
        )

        return self.backbone_model.atomic_model._make_wrapped_sampler(
            map_stat_sampler(
                sampled_func, functools.partial(_pack_spin_stat_sample, self)
            )
        )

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
        preset_out_bias = remap_preset_out_bias(
            normalize_preset_out_bias(preset_out_bias, self.get_type_map()),
            list(range(self.get_ntypes())) + [-1] * self.get_ntypes(),
        )
        spin_sampled_func = self._get_spin_sampled_func(
            merged if callable(merged) else lambda: merged
        )
        self.backbone_model.change_out_bias(
            spin_sampled_func,
            bias_adjust_mode=bias_adjust_mode,
            preset_out_bias=preset_out_bias,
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
    ) -> dict[str, Array]:
        """Return model prediction with raw internal keys.

        Parameters
        ----------
        coord
            The coordinates of the atoms.
            shape: nf x (nloc x 3)
        atype
            The type of atoms. shape: nf x nloc
        spin
            The spins of the atoms.
            shape: nf x (nloc x 3)
        box
            The simulation box. shape: nf x 9
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. nf x nloc x nda
        do_atomic_virial
            If calculate the atomic virial.
        charge_spin
            Frame-level charge and spin conditioning.

        Returns
        -------
        ret_dict
            The result dict of type dict[str,np.ndarray].
            The keys are defined by the `ModelOutputDef`.

        """
        nloc = atype.shape[1]
        coord_updated, atype_updated, coord_corr_for_virial = self.process_spin_input(
            coord, atype, spin
        )
        if aparam is not None:
            aparam = self.expand_aparam(aparam, nloc * 2)
        model_ret = self.backbone_model.call_common(
            coord_updated,
            atype_updated,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            coord_corr_for_virial=coord_corr_for_virial,
            # Spin graph support is not yet implemented; the carry-all graph
            # route diverges on sel-binding spin systems (virtual atoms double
            # the density).  Belt-and-braces: the backbone descriptor already
            # has graph-lower disabled in ``__init__``, but force the legacy
            # dense-nlist path here too until spin-graph support lands.
            neighbor_graph_method="legacy",
        )
        model_ret["energy"] = model_ret["energy"][:, :nloc]
        if "mask" in model_ret:
            model_ret["mask"] = model_ret["mask"][:, :nloc]
        if (
            self.backbone_model.do_grad_r("energy")
            and model_ret.get("energy_derv_r") is not None
        ):
            (
                model_ret["energy_derv_r"],
                model_ret["energy_derv_r_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output(atype, model_ret["energy_derv_r"])
        if (
            self.backbone_model.do_grad_c("energy")
            and do_atomic_virial
            and model_ret.get("energy_derv_c") is not None
        ):
            (
                model_ret["energy_derv_c"],
                model_ret["energy_derv_c_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output(
                atype,
                model_ret["energy_derv_c"],
                add_mag=True,
                virtual_scale=False,
            )
        # Always compute mask_mag from atom types (even when forces are unavailable)
        if "mask_mag" not in model_ret:
            xp = array_api_compat.array_namespace(atype)
            nframes_m, nloc_m = atype.shape[:2]
            atomic_mask = xp.reshape(
                self._lookup_type_values(self.virtual_scale_mask, atype, atype),
                (nframes_m, nloc_m, 1),
            )
            model_ret["mask_mag"] = atomic_mask > 0.0
        return model_ret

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
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Return model prediction with translated user-facing keys.

        Parameters
        ----------
        coord
            The coordinates of the atoms.
            shape: nf x (nloc x 3)
        atype
            The type of atoms. shape: nf x nloc
        spin
            The spins of the atoms.
            shape: nf x (nloc x 3)
        box
            The simulation box. shape: nf x 9
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. nf x nloc x nda
        do_atomic_virial
            If calculate the atomic virial.
        charge_spin
            Frame-level charge and spin conditioning.
        request
            Requested public predictions, or None for all outputs.

        Returns
        -------
        ret_dict
            The result dict with translated keys, e.g.
            ``atom_energy``, ``energy``, ``force``, ``force_mag``.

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
        )
        return translate_output(
            self.model_output_def(),
            model_ret,
            self.output_kind,
            do_atomic_virial=do_atomic_virial,
            request=request,
        )

    def call_common_lower(
        self,
        extended_coord: Array,
        extended_atype: Array,
        extended_spin: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> dict[str, Array]:
        """Return model prediction with raw internal keys. Lower interface that takes
        extended atomic coordinates, types and spins, nlist, and mapping
        as input, and returns the predictions on the extended region.
        The predictions are not reduced.

        Parameters
        ----------
        extended_coord
            coordinates in extended region. nf x (nall x 3).
        extended_atype
            atomic type in extended region. nf x nall.
        extended_spin
            spins in extended region. nf x (nall x 3).
        nlist
            Real-image candidates with shape (nf, nloc, nnei). Include all
            owners and images needed by either site before applying the
            backbone's neighbor limit or pair exclusions. A search radius of
            ``rcut + 2 * max(norm(virtual_scale * spin))`` suffices.
        mapping
            maps the extended indices to local indices. nf x nall.
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. nf x nloc x nda
        do_atomic_virial
            whether calculate atomic virial
        comm_dict
            Optional MPI communication metadata for parallel inference.
        charge_spin
            Frame-level charge and spin conditioning.

        Returns
        -------
        result_dict
            the result dict, defined by the `FittingOutputDef`.

        """
        nframes, nloc = nlist.shape[:2]
        (
            extended_coord_updated,
            extended_atype_updated,
            nlist_updated,
            mapping_updated,
            extended_coord_corr,
        ) = self.process_spin_input_lower(
            extended_coord, extended_atype, extended_spin, nlist, mapping=mapping
        )
        if aparam is not None:
            aparam = self.expand_aparam(aparam, nloc * 2)
        model_ret = self.backbone_model.call_common_lower(
            extended_coord_updated,
            extended_atype_updated,
            nlist_updated,
            mapping=mapping_updated,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            extended_coord_corr=extended_coord_corr,
            comm_dict=comm_dict,
        )
        model_ret["energy"] = model_ret["energy"][:, :nloc]
        if "mask" in model_ret:
            model_ret["mask"] = model_ret["mask"][:, :nloc]
        if (
            self.backbone_model.do_grad_r("energy")
            and model_ret.get("energy_derv_r") is not None
        ):
            (
                model_ret["energy_derv_r"],
                model_ret["energy_derv_r_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output_lower(
                extended_atype, model_ret["energy_derv_r"], nloc
            )
        if (
            self.backbone_model.do_grad_c("energy")
            and do_atomic_virial
            and model_ret.get("energy_derv_c") is not None
        ):
            (
                model_ret["energy_derv_c"],
                model_ret["energy_derv_c_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output_lower(
                extended_atype,
                model_ret["energy_derv_c"],
                nloc,
                add_mag=True,
                virtual_scale=False,
            )
        # Always compute mask_mag from atom types (even when forces are unavailable)
        if "mask_mag" not in model_ret:
            xp = array_api_compat.array_namespace(extended_atype)
            nall = extended_atype.shape[1]
            atomic_mask = xp.reshape(
                self._lookup_type_values(
                    self.virtual_scale_mask, extended_atype, extended_atype
                ),
                (nframes, nall, 1),
            )
            model_ret["mask_mag"] = atomic_mask > 0.0
        return model_ret

    def call_lower(
        self,
        extended_coord: Array,
        extended_atype: Array,
        extended_spin: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Return model prediction with translated user-facing keys. Lower interface.

        Parameters
        ----------
        extended_coord
            coordinates in extended region. nf x (nall x 3).
        extended_atype
            atomic type in extended region. nf x nall.
        extended_spin
            spins in extended region. nf x (nall x 3).
        nlist
            Real-image candidates with shape (nf, nloc, nnei). Include all
            owners and images needed by either site before applying the
            backbone's neighbor limit or pair exclusions. A search radius of
            ``rcut + 2 * max(norm(virtual_scale * spin))`` suffices.
        mapping
            maps the extended indices to local indices. nf x nall.
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. nf x nloc x nda
        do_atomic_virial
            whether calculate atomic virial
        charge_spin
            Frame-level charge and spin conditioning.
        request
            Requested public predictions, or None for all outputs.

        Returns
        -------
        result_dict
            The result dict with translated keys, e.g.
            ``atom_energy``, ``energy``, ``extended_force``, ``extended_force_mag``.

        """
        model_ret = self.call_common_lower(
            extended_coord,
            extended_atype,
            extended_spin,
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
        )
        return translate_output(
            self.model_output_def(),
            model_ret,
            self.output_kind,
            local=False,
            do_atomic_virial=do_atomic_virial,
            request=request,
        )

    def translated_output_def(self) -> dict[str, OutputVariableDef]:
        """Describe local energies and their Cartesian and magnetic derivatives."""
        return self.model_output_def().translated(self.output_kind)
