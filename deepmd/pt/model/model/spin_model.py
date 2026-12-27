# SPDX-License-Identifier: LGPL-3.0-or-later
import functools
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import torch

from deepmd.config.output_bias import (
    normalize_preset_out_bias,
    remap_preset_out_bias,
)
from deepmd.dpmodel import (
    ModelOutputDef,
)
from deepmd.dpmodel.spin import (
    Spin,
)
from deepmd.dpmodel.stats.output import (
    get_redu_stat_scanner,
)
from deepmd.pt.model.atomic_model import (
    DPAtomicModel,
)
from deepmd.pt.model.descriptor.sezm import (
    DescrptSeZM,
)
from deepmd.pt_expt.neighbor.virtual import (
    concat_switch_virtual,
)
from deepmd.pt_expt.runtime.tensor import (
    to_torch_tensor,
)
from deepmd.utils.path import (
    DPPath,
)

from .make_model import (
    make_model,
)

_NATOMS_VEC_KEYS = ("natoms", "real_natoms_vec")
_SPIN_STAT_RESERVED_KEYS = frozenset(
    {"coord", "atype", "spin", "natoms", "real_natoms_vec", "aparam"}
)


def _expand_natoms_vec_for_virtual_spin(natoms: torch.Tensor) -> torch.Tensor:
    """Expand a DeePMD natoms vector for the virtual-atom spin layout.

    The leading two entries count local and extended atoms; they are doubled
    to reflect real/virtual atom pairs. Per-type counts are duplicated so that
    virtual spin slots inherit the population of their real counterparts.

    Parameters
    ----------
    natoms
        Natoms vector with shape ``(nframes, ntypes_real + 2)``.

    Returns
    -------
    torch.Tensor
        Expanded vector with shape ``(nframes, 2 * ntypes_real + 2)``.
    """
    return torch.cat(
        [2 * natoms[:, :2], natoms[:, 2:], natoms[:, 2:]],
        dim=-1,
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
    for item_key in sample:
        if item_key not in _SPIN_STAT_RESERVED_KEYS:
            packed[item_key] = sample[item_key]
    return packed


def _lookup_type_values(values: torch.Tensor, atype: torch.Tensor) -> torch.Tensor:
    """
    Gather one scalar value per atom type, mapping virtual atom types to zero.

    ``values[atype]`` is semantically equivalent for real atoms, but
    AOTInductor may lower that advanced-indexing form to a CUDA
    ``index.Tensor`` shim even for a CPU ``.pt2`` package. ``index_select``
    keeps the exported spin graph device stable.

    Padding slots carry ``atype == -1``: ``deepmd/data/reader.py`` appends it as
    the virtual-atom padding for mixed-type systems, and batched extended
    regions are padded to a uniform ``nall``. Those are placeholders, not
    Python-style indices from the end of the type table, so they get zero
    rather than row 0's value — otherwise a padded slot picks up a real spin
    scale and mask whenever type 0 is magnetic. This matches
    ``SpinModel._lookup_type_values`` in ``deepmd/dpmodel/model/spin_model.py``.
    """
    long_atype = atype.to(dtype=torch.long)
    real_atom = long_atype >= 0
    # index_select rejects negative indices, unlike advanced indexing.
    flat_atype = torch.clamp_min(long_atype.reshape(-1), 0)
    gathered = torch.index_select(values.to(atype.device), 0, flat_atype).view(
        atype.shape
    )
    return torch.where(real_atom, gathered, torch.zeros_like(gathered))


class SpinModel(torch.nn.Module):
    """A spin model wrapper, with spin input preprocess and output split."""

    def __init__(
        self,
        backbone_model: DPAtomicModel,
        spin: Spin,
    ) -> None:
        """Initialize a spin wrapper around a compatible backbone."""
        if any(isinstance(module, DescrptSeZM) for module in backbone_model.modules()):
            raise ValueError("DPA4/SeZM spin models require a native spin model.")
        super().__init__()
        self.backbone_model = backbone_model
        self.spin = spin
        self.ntypes_real = self.spin.ntypes_real
        self.virtual_scale_mask = to_torch_tensor(self.spin.get_virtual_scale_mask())
        self.spin_mask = to_torch_tensor(self.spin.get_spin_mask())

    def process_spin_input(
        self, coord: torch.Tensor, atype: torch.Tensor, spin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate virtual coordinates and types, concat into the input.

        Returns
        -------
        coord_spin : torch.Tensor
            Concatenated coordinates with shape (nframes, 2*nloc, 3).
        atype_spin : torch.Tensor
            Concatenated atom types with shape (nframes, 2*nloc).
        coord_corr : torch.Tensor
            Coordinate correction for virial with shape (nframes, 2*nloc, 3).
        """
        nframes, nloc = atype.shape
        coord = coord.reshape(nframes, nloc, 3)
        spin = spin.reshape(nframes, nloc, 3)
        # Keep virtual placeholders at -1 instead of offsetting them into a
        # real type of the spin half of the type table.
        virtual_atype = torch.where(
            atype >= 0, atype + self.ntypes_real, torch.full_like(atype, -1)
        )
        atype_spin = torch.concat([atype, virtual_atype], dim=-1)
        # spin_dist = s_i * \mu_i
        spin_dist = spin * _lookup_type_values(
            self.virtual_scale_mask,
            atype,
        ).reshape([nframes, nloc, 1])
        virtual_coord = coord + spin_dist
        coord_spin = torch.concat([coord, virtual_coord], dim=-2)
        # for spin virial corr
        coord_corr = torch.concat([torch.zeros_like(coord), -spin_dist], dim=-2)
        return coord_spin, atype_spin, coord_corr

    def process_spin_input_lower(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        extended_spin: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor
    ]:
        """
        Add `extended_spin` into `extended_coord` to generate virtual atoms, and extend `nlist` and `mapping`.

        Returns
        -------
        extended_coord_updated : torch.Tensor
            Updated coordinates with virtual atoms, shape (nframes, 2*nall, 3).
        extended_atype_updated : torch.Tensor
            Updated atom types with virtual atoms, shape (nframes, 2*nall).
        nlist_updated : torch.Tensor
            Updated neighbor list including virtual atoms.
        mapping_updated : torch.Tensor or None
            Updated mapping indices, or None if input mapping is None.
        extended_coord_corr : torch.Tensor
            Coordinate correction for virial with shape (nframes, 2*nall, 3).

        Notes
        -----
        The final `extended_coord_updated` with shape [nframes, nall + nall, 3] has the following order:
        - [:, :nloc]: original nloc real atoms.
        - [:, nloc: nloc + nloc]: virtual atoms corresponding to nloc real atoms.
        - [:, nloc + nloc: nloc + nall]: ghost real atoms.
        - [:, nloc + nall: nall + nall]: virtual atoms corresponding to ghost real atoms.
        """
        nframes, nall = extended_coord.shape[:2]
        nloc = nlist.shape[1]
        extended_spin_dist = extended_spin * _lookup_type_values(
            self.virtual_scale_mask,
            extended_atype,
        ).reshape([nframes, nall, 1])
        virtual_extended_coord = extended_coord + extended_spin_dist
        virtual_extended_atype = torch.where(
            extended_atype >= 0,
            extended_atype + self.ntypes_real,
            torch.full_like(extended_atype, -1),
        )
        extended_coord_updated = concat_switch_virtual(
            extended_coord, virtual_extended_coord, nloc
        )
        # for spin virial corr
        extended_coord_corr = concat_switch_virtual(
            torch.zeros_like(extended_coord), -extended_spin_dist, nloc
        )
        extended_atype_updated = concat_switch_virtual(
            extended_atype, virtual_extended_atype, nloc
        )
        if mapping is not None:
            virtual_mapping = mapping + nloc
            mapping_updated = concat_switch_virtual(mapping, virtual_mapping, nloc)
        else:
            mapping_updated = None
        # extend the nlist
        nlist_updated = self.extend_nlist(extended_atype, nlist)
        return (
            extended_coord_updated,
            extended_atype_updated,
            nlist_updated,
            mapping_updated,
            extended_coord_corr,
        )

    def process_spin_output(
        self,
        atype: torch.Tensor,
        out_tensor: torch.Tensor,
        add_mag: bool = True,
        virtual_scale: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Split the output both real and virtual atoms, and scale the latter.
        add_mag: whether to add magnetic tensor onto the real tensor.
            Default: True. e.g. True for forces and False for atomic virials on real atoms.
        virtual_scale: whether to scale the magnetic tensor with virtual scale factor.
            Default: True. e.g. True for forces and False for atomic virials on virtual atoms.
        """
        nframes, nloc_double = out_tensor.shape[:2]
        nloc = nloc_double // 2
        if virtual_scale:
            virtual_scale_mask = self.virtual_scale_mask.to(atype.device)
        else:
            virtual_scale_mask = self.spin_mask.to(atype.device)
        atomic_mask = _lookup_type_values(virtual_scale_mask, atype).reshape(
            [nframes, nloc, 1]
        )
        out_real, out_mag = torch.split(out_tensor, [nloc, nloc], dim=1)
        if add_mag:
            out_real = out_real + out_mag
        shape2 = 1
        for ss in out_real.shape[2:]:
            shape2 *= ss
        out_mag = (out_mag.view([nframes, nloc, shape2]) * atomic_mask).view(
            out_mag.shape
        )
        return out_real, out_mag, atomic_mask > 0.0

    def process_spin_output_lower(
        self,
        extended_atype: torch.Tensor,
        extended_out_tensor: torch.Tensor,
        nloc: int,
        add_mag: bool = True,
        virtual_scale: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Split the extended output of both real and virtual atoms with switch, and scale the latter.
        add_mag: whether to add magnetic tensor onto the real tensor.
            Default: True. e.g. True for forces and False for atomic virials on real atoms.
        virtual_scale: whether to scale the magnetic tensor with virtual scale factor.
            Default: True. e.g. True for forces and False for atomic virials on virtual atoms.
        """
        nframes, nall_double = extended_out_tensor.shape[:2]
        nall = nall_double // 2
        if virtual_scale:
            virtual_scale_mask = self.virtual_scale_mask.to(extended_atype.device)
        else:
            virtual_scale_mask = self.spin_mask.to(extended_atype.device)
        atomic_mask = _lookup_type_values(
            virtual_scale_mask,
            extended_atype,
        ).reshape([nframes, nall, 1])
        extended_out_real = torch.cat(
            [
                extended_out_tensor[:, :nloc],
                extended_out_tensor[:, nloc + nloc : nloc + nall],
            ],
            dim=1,
        )
        extended_out_mag = torch.cat(
            [
                extended_out_tensor[:, nloc : nloc + nloc],
                extended_out_tensor[:, nloc + nall :],
            ],
            dim=1,
        )
        if add_mag:
            extended_out_real = extended_out_real + extended_out_mag
        shape2 = 1
        for ss in extended_out_tensor.shape[2:]:
            shape2 *= ss
        extended_out_mag = (
            extended_out_mag.view([nframes, nall, shape2]) * atomic_mask
        ).view(extended_out_mag.shape)
        return extended_out_real, extended_out_mag, atomic_mask > 0.0

    @staticmethod
    def extend_nlist(extended_atype: torch.Tensor, nlist: torch.Tensor) -> torch.Tensor:
        nframes, nloc, nnei = nlist.shape
        nall = extended_atype.shape[1]
        nlist_mask = nlist != -1
        nlist[nlist == -1] = 0
        nlist_shift = nlist + nall
        nlist[~nlist_mask] = -1
        nlist_shift[~nlist_mask] = -1
        self_real = (
            torch.arange(0, nloc, dtype=nlist.dtype, device=nlist.device)
            .view(1, -1, 1)
            .expand(nframes, -1, -1)
        )
        self_spin = self_real + nall
        # real atom's neighbors: self spin + real neighbor + virtual neighbor
        # nf x nloc x (1 + nnei + nnei)
        real_nlist = torch.cat([self_spin, nlist, nlist_shift], dim=-1)
        # spin atom's neighbors: real + real neighbor + virtual neighbor
        # nf x nloc x (1 + nnei + nnei)
        spin_nlist = torch.cat([self_real, nlist, nlist_shift], dim=-1)
        # nf x (nloc + nloc) x (1 + nnei + nnei)
        extended_nlist = torch.cat([real_nlist, spin_nlist], dim=-2)
        # update the index for switch
        first_part_index = (nloc <= extended_nlist) & (extended_nlist < nall)
        second_part_index = (nall <= extended_nlist) & (extended_nlist < (nall + nloc))
        extended_nlist[first_part_index] += nloc
        extended_nlist[second_part_index] -= nall - nloc
        return extended_nlist

    @staticmethod
    def expand_aparam(aparam: torch.Tensor, nloc: int) -> torch.Tensor:
        """Expand the atom parameters for virtual atoms if necessary."""
        nframes, natom, numb_aparam = aparam.shape
        if natom == nloc:  # good
            pass
        elif natom < nloc:  # for spin with virtual atoms
            aparam = torch.concat(
                [
                    aparam,
                    torch.zeros(
                        [nframes, nloc - natom, numb_aparam],
                        device=aparam.device,
                        dtype=aparam.dtype,
                    ),
                ],
                dim=1,
            )
        else:
            raise ValueError(
                f"get an input aparam with {aparam.shape[1]} inputs, ",
                f"which is larger than {nloc} atoms.",
            )
        return aparam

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

    @torch.jit.export
    def get_type_map(self) -> list[str]:
        """Get the type map."""
        tmap = self.backbone_model.get_type_map()
        ntypes = len(tmap) // 2  # ignore the virtual type
        return tmap[:ntypes]

    @torch.jit.export
    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return len(self.get_type_map())

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference of the backbone fitting into its bias."""
        self.backbone_model.fold_vacuum_reference()

    @torch.jit.export
    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.backbone_model.get_rcut()

    @torch.jit.export
    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return self.backbone_model.get_dim_fparam()

    @torch.jit.export
    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return self.backbone_model.get_dim_aparam()

    @torch.jit.export
    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.
        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.backbone_model.get_sel_type()

    @torch.jit.export
    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).
        If False, the shape is (nframes, nloc, ndim).
        """
        return self.backbone_model.is_aparam_nall()

    @torch.jit.export
    def model_output_type(self) -> list[str]:
        """Get the output type for the model."""
        return self.backbone_model.model_output_type()

    @torch.jit.export
    def get_model_def_script(self) -> str:
        """Get the model definition script."""
        return self.backbone_model.get_model_def_script()

    @torch.jit.export
    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum neighbor distance."""
        return self.backbone_model.get_min_nbor_dist()

    @torch.jit.export
    def get_nnei(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        # for C++ interface
        if not self.backbone_model.mixed_types():
            return self.backbone_model.get_nnei() // 2  # ignore the virtual selected
        else:
            return self.backbone_model.get_nnei()

    @torch.jit.export
    def get_nsel(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        if not self.backbone_model.mixed_types():
            return self.backbone_model.get_nsel() // 2  # ignore the virtual selected
        else:
            return self.backbone_model.get_nsel()

    @torch.jit.export
    def has_spin(self) -> bool:
        """Returns whether it has spin input and output."""
        return True

    def export_lower_input_kind(self) -> str:
        """Return the dense ABI used by the virtual-atom spin model.

        Returns
        -------
        str
            ``"nlist"``, because virtual atoms are expanded inside the
            bounded neighbor-list contract.
        """
        return "nlist"

    @torch.jit.export
    def has_message_passing(self) -> bool:
        """Returns whether the model has message passing."""
        return self.backbone_model.has_message_passing()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Returns whether the model needs sorted nlist when using `forward_lower`."""
        return self.backbone_model.need_sorted_nlist_for_lower()

    def model_output_def(self) -> ModelOutputDef:
        """Get the output def for the model."""
        model_output_type = self.backbone_model.model_output_type()
        if "mask" in model_output_type:
            model_output_type.pop(model_output_type.index("mask"))
        var_name = model_output_type[0]
        backbone_model_atomic_output_def = self.backbone_model.atomic_output_def()
        backbone_model_atomic_output_def[var_name].magnetic = True
        return ModelOutputDef(backbone_model_atomic_output_def)

    def __getattr__(self, name: str) -> Any:
        """Get attribute from the wrapped model."""
        if (
            name == "backbone_model"
        ):  # torch.nn.Module will exclude modules to self.__dict__["_modules"]
            return self.__dict__["_modules"]["backbone_model"]
        elif name in self.__dict__:
            return self.__dict__[name]
        else:
            return getattr(self.backbone_model, name)

    def _get_spin_sampled_func(
        self, sampled_func: Callable[[], list[dict]]
    ) -> Callable[[], list[dict]]:
        return self.backbone_model.atomic_model._make_wrapped_sampler(
            self._spin_stat_sampler(sampled_func)
        )

    def _spin_stat_sampler(
        self, sampled_func: Callable[[], list[dict]]
    ) -> Callable[[], list[dict]]:
        self.validate_stat_sampler(sampled_func)

        @functools.lru_cache
        def spin_sampled_func() -> list[dict]:
            return [_pack_spin_stat_sample(self, sys) for sys in sampled_func()]

        return spin_sampled_func

    @staticmethod
    def validate_stat_sampler(sampled_func: Callable[[], list[dict]]) -> None:
        if get_redu_stat_scanner(sampled_func) is not None:
            raise ValueError(
                "data_stat_full is unsupported for virtual-atom spin models; set data_stat_full=false to use sampled statistics"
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
                Each element, `merged[i]`, is a data dictionary containing `keys`: `torch.Tensor`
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

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict[str, Any]]],
        stat_file_path: DPPath | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """
        Compute or load the statistics parameters of the model,
        such as mean and standard deviation of descriptors or the energy bias of the fitting net.
        When `sampled` is provided, all the statistics parameters will be calculated (or re-calculated for update),
        and saved in the `stat_file_path`(s).
        When `sampled` is not provided, it will check the existence of `stat_file_path`(s)
        and load the calculated statistics parameters.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        stat_file_path
            The dictionary of paths to the statistics files.
        preset_observed_type
            Atom types known to occur in the sampled data, if already computed.
        """
        self.backbone_model.compute_or_load_stat(
            self._spin_stat_sampler(sampled_func),
            stat_file_path,
            preset_observed_type=preset_observed_type,
        )

    def forward_common(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        nframes, nloc = atype.shape
        coord_updated, atype_updated, coord_corr_for_virial = self.process_spin_input(
            coord, atype, spin
        )
        if aparam is not None:
            aparam = self.expand_aparam(aparam, nloc * 2)
        model_ret = self.backbone_model.forward_common(
            coord_updated,
            atype_updated,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            coord_corr_for_virial=coord_corr_for_virial,
        )
        model_output_type = self.backbone_model.model_output_type()
        if "mask" in model_output_type:
            model_output_type.pop(model_output_type.index("mask"))
        var_name = model_output_type[0]
        model_ret[f"{var_name}"] = torch.split(
            model_ret[f"{var_name}"], [nloc, nloc], dim=1
        )[0]
        if "mask" in model_ret:
            model_ret["mask"] = model_ret["mask"][:, :nloc]
        if self.backbone_model.do_grad_r(var_name):
            (
                model_ret[f"{var_name}_derv_r"],
                model_ret[f"{var_name}_derv_r_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output(atype, model_ret[f"{var_name}_derv_r"])
        if self.backbone_model.do_grad_c(var_name) and do_atomic_virial:
            (
                model_ret[f"{var_name}_derv_c"],
                model_ret[f"{var_name}_derv_c_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output(
                atype,
                model_ret[f"{var_name}_derv_c"],
                add_mag=True,
                virtual_scale=False,
            )
        return model_ret

    def forward_common_lower(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        extended_spin: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        comm_dict: dict[str, torch.Tensor] | None = None,
        extra_nlist_sort: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        nframes, nloc = nlist.shape[:2]
        (
            extended_coord_updated,
            extended_atype_updated,
            nlist_updated,
            mapping_updated,
            extended_coord_corr_for_virial,
        ) = self.process_spin_input_lower(
            extended_coord, extended_atype, extended_spin, nlist, mapping=mapping
        )
        if aparam is not None:
            aparam = self.expand_aparam(aparam, nloc * 2)
        model_ret = self.backbone_model.forward_common_lower(
            extended_coord_updated,
            extended_atype_updated,
            nlist_updated,
            mapping=mapping_updated,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            comm_dict=comm_dict,
            extra_nlist_sort=extra_nlist_sort,
            extended_coord_corr=extended_coord_corr_for_virial,
        )
        model_output_type = self.backbone_model.model_output_type()
        if "mask" in model_output_type:
            model_output_type.pop(model_output_type.index("mask"))
        var_name = model_output_type[0]
        model_ret[f"{var_name}"] = torch.split(
            model_ret[f"{var_name}"], [nloc, nloc], dim=1
        )[0]
        if "mask" in model_ret:
            model_ret["mask"] = model_ret["mask"][:, :nloc]
        if self.backbone_model.do_grad_r(var_name):
            (
                model_ret[f"{var_name}_derv_r"],
                model_ret[f"{var_name}_derv_r_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output_lower(
                extended_atype, model_ret[f"{var_name}_derv_r"], nloc
            )
        if self.backbone_model.do_grad_c(var_name) and do_atomic_virial:
            (
                model_ret[f"{var_name}_derv_c"],
                model_ret[f"{var_name}_derv_c_mag"],
                model_ret["mask_mag"],
            ) = self.process_spin_output_lower(
                extended_atype,
                model_ret[f"{var_name}_derv_c"],
                nloc,
                add_mag=True,
                virtual_scale=False,
            )
        return model_ret

    def serialize(self) -> dict:
        return {
            "type": "spin_ener",
            "backbone_model": self.backbone_model.serialize(),
            "spin": self.spin.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "SpinModel":
        data = data.copy()
        data.pop("type", None)
        backbone_model_obj = make_model(DPAtomicModel).deserialize(
            data["backbone_model"]
        )
        spin = Spin.deserialize(data["spin"])
        return cls(
            backbone_model=backbone_model_obj,
            spin=spin,
        )


class SpinEnergyModel(SpinModel):
    """A spin model for energy."""

    model_type = "ener"

    def __init__(
        self,
        backbone_model: DPAtomicModel,
        spin: Spin,
    ) -> None:
        super().__init__(backbone_model, spin)

    def translated_output_def(self) -> dict[str, Any]:
        out_def_data = self.model_output_def().get_data()
        output_def = {
            "atom_energy": out_def_data["energy"],
            "energy": out_def_data["energy_redu"],
            "mask_mag": out_def_data["mask_mag"],
        }
        if self.do_grad_r("energy"):
            output_def["force"] = deepcopy(out_def_data["energy_derv_r"])
            output_def["force"].squeeze(-2)
            output_def["force_mag"] = deepcopy(out_def_data["energy_derv_r_mag"])
            output_def["force_mag"].squeeze(-2)
        if self.do_grad_c("energy"):
            output_def["virial"] = deepcopy(out_def_data["energy_derv_c_redu"])
            output_def["virial"].squeeze(-2)
            output_def["atom_virial"] = deepcopy(out_def_data["energy_derv_c"])
            output_def["atom_virial"].squeeze(-2)
        if "mask" in out_def_data:
            output_def["mask"] = out_def_data["mask"]
        return output_def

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
    ) -> dict[str, torch.Tensor]:
        model_ret = self.forward_common(
            coord,
            atype,
            spin,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
        )
        model_predict = {}
        model_predict["atom_energy"] = model_ret["energy"]
        model_predict["energy"] = model_ret["energy_redu"]
        model_predict["mask_mag"] = model_ret["mask_mag"]
        if "mask" in model_ret:
            model_predict["mask"] = model_ret["mask"]
        if self.backbone_model.do_grad_r("energy"):
            model_predict["force"] = model_ret["energy_derv_r"].squeeze(-2)
            model_predict["force_mag"] = model_ret["energy_derv_r_mag"].squeeze(-2)
        if self.backbone_model.do_grad_c("energy"):
            model_predict["virial"] = model_ret["energy_derv_c_redu"].squeeze(-2)
            if do_atomic_virial:
                model_predict["atom_virial"] = model_ret["energy_derv_c"].squeeze(-2)
        return model_predict

    @torch.jit.export
    def forward_lower(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        extended_spin: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        comm_dict: dict[str, torch.Tensor] | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        model_ret = self.forward_common_lower(
            extended_coord,
            extended_atype,
            extended_spin,
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            comm_dict=comm_dict,
            extra_nlist_sort=self.backbone_model.need_sorted_nlist_for_lower(),
        )
        model_predict = {}
        model_predict["atom_energy"] = model_ret["energy"]
        model_predict["energy"] = model_ret["energy_redu"]
        model_predict["extended_mask_mag"] = model_ret["mask_mag"]
        if "mask" in model_ret:
            model_predict["mask"] = model_ret["mask"]
        if self.backbone_model.do_grad_r("energy"):
            model_predict["extended_force"] = model_ret["energy_derv_r"].squeeze(-2)
            model_predict["extended_force_mag"] = model_ret[
                "energy_derv_r_mag"
            ].squeeze(-2)
        if self.backbone_model.do_grad_c("energy"):
            model_predict["virial"] = model_ret["energy_derv_c_redu"].squeeze(-2)
            if do_atomic_virial:
                model_predict["extended_virial"] = model_ret["energy_derv_c"].squeeze(
                    -2
                )
        return model_predict
