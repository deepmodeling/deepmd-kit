# SPDX-License-Identifier: LGPL-3.0-or-later

import functools
import logging
from collections.abc import (
    Callable,
)
from typing import (
    NoReturn,
    Optional,
)

import torch

from deepmd.config.output_bias import (
    check_preset_out_bias,
    normalize_preset_out_bias,
    preset_out_bias_rows,
    recover_nonfinite_preset_bias,
    remap_preset_out_bias,
)
from deepmd.config.type_map import (
    get_index_between_two_maps,
    map_atom_exclude_types,
    map_pair_exclude_types,
)
from deepmd.dpmodel.atomic_model import (
    make_base_atomic_model,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.stats.bias import (
    collect_observed_types,
)
from deepmd.dpmodel.stats.output import (
    get_redu_stat_scanner,
)
from deepmd.pt.utils import (
    AtomExcludeMask,
    PairExcludeMask,
)
from deepmd.pt.utils.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.pt.utils.stat import (
    compute_output_stats,
)
from deepmd.pt.utils.utils import (
    to_numpy_array,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.tensor import (
    to_torch_tensor,
)
from deepmd.utils.path import (
    DPPath,
)

log = logging.getLogger(__name__)
dtype = env.GLOBAL_PT_FLOAT_PRECISION

BaseAtomicModel_ = make_base_atomic_model(torch.Tensor)


class BaseAtomicModel(torch.nn.Module, BaseAtomicModel_):
    """The base of atomic model.

    Parameters
    ----------
    type_map
        Mapping atom type to the name (str) of the type.
        For example `type_map[1]` gives the name of the type 1.
    atom_exclude_types
        Exclude the atomic contribution of the given types
    pair_exclude_types
        Exclude the pair of atoms of the given types from computing the output
        of the atomic model. Implemented by removing the pairs from the nlist.
    rcond : float, optional
        The condition number for the regression of atomic energy.
    preset_out_bias : dict, optional
        Preset output bias, typically the atomic energy in vacuum, keyed by output
        name. An assigned output is fixed by the preset: every type that occurs in
        the data must be assigned and no statistics are computed for it. The value
        is a list with one entry per type (None leaves a type unassigned), a dict
        keyed by element name, or the name of a bundled table or the path of a
        JSON file holding such a dict.

    """

    def __init__(
        self,
        type_map: list[str],
        atom_exclude_types: list[int] = [],
        pair_exclude_types: list[tuple[int, int]] = [],
        rcond: float | None = None,
        preset_out_bias: dict | None = None,
        data_stat_protect: float = 1e-2,
    ) -> None:
        torch.nn.Module.__init__(self)
        BaseAtomicModel_.__init__(self)
        self.type_map = type_map
        self.reinit_atom_exclude(atom_exclude_types)
        self.reinit_pair_exclude(pair_exclude_types)
        self.rcond = rcond
        self.preset_out_bias = normalize_preset_out_bias(preset_out_bias, type_map)
        self.data_stat_protect = data_stat_protect
        self._observed_type: list[str] | None = None

    @property
    def observed_type(self) -> list[str] | None:
        """Get the observed element type list from data statistics."""
        return self._observed_type

    def _collect_and_set_observed_type(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: "DPPath | None",
        preset_observed_type: list[str] | None,
    ) -> None:
        """Collect observed types with priority: preset > stat_file > compute.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames.
        stat_file_path
            The path to the statistics files (should already include type_map suffix).
        preset_observed_type
            User-specified observed types that take highest priority.
        """
        from deepmd.dpmodel.stats.bias import (
            _restore_observed_type_from_file,
            _save_observed_type_to_file,
            collect_observed_types,
            observed_types_from_counts,
        )

        if preset_observed_type is not None:
            self._observed_type = preset_observed_type
        else:
            observed = _restore_observed_type_from_file(stat_file_path)
            if observed is None:
                scanner = get_redu_stat_scanner(sampled_func)
                if scanner is not None:
                    observed = observed_types_from_counts(
                        scanner.natoms_total(len(self.type_map)), self.type_map
                    )
                else:
                    observed = collect_observed_types(sampled_func(), self.type_map)
                _save_observed_type_to_file(stat_file_path, observed)
            self._observed_type = observed

    def init_out_stat(self) -> None:
        """Initialize the output bias."""
        ntypes = self.get_ntypes()
        self.bias_keys: list[str] = list(self.fitting_output_def().keys())
        check_preset_out_bias(self.preset_out_bias, self.bias_keys)
        self.max_out_size = max(
            [self.atomic_output_def()[kk].size for kk in self.bias_keys]
        )
        self.n_out = len(self.bias_keys)
        out_bias_data = self._default_bias()
        out_std_data = self._default_std()
        self.register_buffer("out_bias", out_bias_data)
        self.register_buffer("out_std", out_std_data)

    def get_out_bias(self) -> torch.Tensor:
        """Get the output bias."""
        return self.out_bias

    def set_out_bias(self, out_bias: torch.Tensor) -> None:
        """Set the output bias."""
        self.out_bias = out_bias

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        if key in ["out_bias"]:
            self.out_bias = value
        elif key in ["out_std"]:
            self.out_std = value
        else:
            raise KeyError(key)

    def __getitem__(self, key: str) -> torch.Tensor:
        if key in ["out_bias"]:
            return self.out_bias
        elif key in ["out_std"]:
            return self.out_std
        else:
            raise KeyError(key)

    @torch.jit.export
    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.type_map

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference into the fitting bias; nothing to fold without a fitting network."""
        return

    def get_compute_stats_distinguish_types(self) -> bool:
        """Get whether the fitting net computes stats which are not distinguished between different types of atoms."""
        return True

    def get_intensive(self) -> bool:
        """Whether the fitting property is intensive."""
        return False

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return False

    def get_default_fparam(self) -> torch.Tensor | None:
        """Get the default frame parameters."""
        return None

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return False

    @torch.jit.export
    def get_dim_chg_spin(self) -> int:
        """Get the dimension of charge_spin input."""
        return 0

    def has_default_chg_spin(self) -> bool:
        """Check if the model has default charge_spin values."""
        return False

    def get_default_chg_spin(self) -> torch.Tensor | None:
        """Get the default charge_spin values."""
        return None

    def _make_wrapped_sampler(
        self,
        sampled_func: Callable[[], list[dict]],
    ) -> Callable[[], list[dict]]:
        """Wrap the sampled function with exclusion types and default fparam.

        The returned callable is cached so that the sampling (which may be
        expensive) is performed at most once.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data
            systems.

        Returns
        -------
        Callable[[], list[dict]]
            A cached wrapper around *sampled_func* that additionally sets
            ``pair_exclude_types``, ``atom_exclude_types`` and default
            ``fparam`` on every sample dict when applicable.
        """

        @functools.lru_cache
        def wrapped_sampler() -> list[dict]:
            sampled = sampled_func()
            if not sampled:
                return sampled
            if self.pair_excl is not None:
                pair_exclude_types = self.pair_excl.get_exclude_types()
                for sample in sampled:
                    sample["pair_exclude_types"] = list(pair_exclude_types)
            if self.atom_excl is not None:
                atom_exclude_types = self.atom_excl.get_exclude_types()
                for sample in sampled:
                    sample["atom_exclude_types"] = list(atom_exclude_types)
            if (
                "find_fparam" not in sampled[0]
                and "fparam" not in sampled[0]
                and self.has_default_fparam()
            ):
                default_fparam = self.get_default_fparam()
                if default_fparam is not None:
                    for sample in sampled:
                        nframe = sample["atype"].shape[0]
                        sample["fparam"] = default_fparam.repeat(nframe, 1)
            return sampled

        # the full-data scanner, when the trainer attached one, is part of the
        # sampler contract and must survive wrapping
        wrapped_sampler.redu_stat_scanner = get_redu_stat_scanner(sampled_func)
        return wrapped_sampler

    def reinit_atom_exclude(
        self,
        exclude_types: list[int] = [],
    ) -> None:
        self.atom_exclude_types = exclude_types
        if exclude_types == []:
            self.atom_excl = None
        else:
            self.atom_excl = AtomExcludeMask(self.get_ntypes(), self.atom_exclude_types)

    def reinit_pair_exclude(
        self,
        exclude_types: list[tuple[int, int]] = [],
    ) -> None:
        self.pair_exclude_types = exclude_types
        if exclude_types == []:
            self.pair_excl = None
        else:
            self.pair_excl = PairExcludeMask(self.get_ntypes(), self.pair_exclude_types)

    # to make jit happy...
    def make_atom_mask(
        self,
        atype: torch.Tensor,
    ) -> torch.Tensor:
        """The atoms with type < 0 are treated as virtual atoms,
        which serves as place-holders for multi-frame calculations
        with different number of atoms in different frames.

        Parameters
        ----------
        atype
            Atom types. >= 0 for real atoms <0 for virtual atoms.

        Returns
        -------
        mask
            True for real atoms and False for virtual atoms.

        """
        # supposed to be supported by all backends
        return atype >= 0

    def atomic_output_def(self) -> FittingOutputDef:
        old_def = self.fitting_output_def()
        old_list = list(old_def.get_data().values())
        return FittingOutputDef(
            old_list  # noqa:RUF005
            + [
                OutputVariableDef(
                    name="mask",
                    shape=[1],
                    reducible=False,
                    r_differentiable=False,
                    c_differentiable=False,
                )
            ]
        )

    def forward_common_atomic(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        comm_dict: dict[str, torch.Tensor] | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Common interface for atomic inference.

        This method accept extended coordinates, extended atom typs, neighbor list,
        and predict the atomic contribution of the fit property.

        Parameters
        ----------
        extended_coord
            extended coordinates, shape: nf x (nall x 3)
        extended_atype
            extended atom typs, shape: nf x nall
            for a type < 0 indicating the atomic is virtual.
        nlist
            neighbor list, shape: nf x nloc x nsel
        mapping
            extended to local index mapping, shape: nf x nall
        fparam
            frame parameters, shape: nf x dim_fparam
        aparam
            atomic parameter, shape: nf x nloc x dim_aparam
        comm_dict
            The data needed for communication for parallel inference.

        Returns
        -------
        ret_dict
            dict of output atomic properties.
            should implement the definition of `fitting_output_def`.
            ret_dict["mask"] of shape nf x nloc will be provided.
            ret_dict["mask"][ff,ii] == 1 indicating the ii-th atom of the ff-th frame is real.
            ret_dict["mask"][ff,ii] == 0 indicating the ii-th atom of the ff-th frame is virtual.

        """
        _, nloc, _ = nlist.shape
        atype = extended_atype[:, :nloc]

        if self.pair_excl is not None:
            pair_mask = self.pair_excl(nlist, extended_atype)
            # exclude neighbors in the nlist
            nlist = torch.where(pair_mask == 1, nlist, -1)

        ext_atom_mask = self.make_atom_mask(extended_atype)
        ret_dict = self.forward_atomic(
            extended_coord,
            torch.where(ext_atom_mask, extended_atype, 0),
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            comm_dict=comm_dict,
            charge_spin=charge_spin,
        )
        ret_dict = self.apply_out_stat(ret_dict, atype)

        # nf x nloc
        atom_mask = ext_atom_mask[:, :nloc].to(torch.int32)
        if self.atom_excl is not None:
            atom_mask *= self.atom_excl(atype)

        for kk in ret_dict.keys():
            out_shape = ret_dict[kk].shape
            out_shape2 = 1
            for ss in out_shape[2:]:
                out_shape2 *= ss
            ret_dict[kk] = (
                ret_dict[kk].reshape([out_shape[0], out_shape[1], out_shape2])
                * atom_mask[:, :, None]
            ).view(out_shape)
        ret_dict["mask"] = atom_mask

        return ret_dict

    def forward(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        comm_dict: dict[str, torch.Tensor] | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_common_atomic(
            extended_coord,
            extended_atype,
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            comm_dict=comm_dict,
            charge_spin=charge_spin,
        )

    def has_embedding(self) -> bool:
        """Whether this atomic model can produce ``forward_embedding`` outputs.

        False for atomic models without a descriptor-fitting pair (e.g. a pure
        tabulated pair potential); linear combinations report True when any
        sub-model supports it.
        """
        return False

    def forward_embedding(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Extract model embeddings; only implemented by descriptor-fitting models.

        Defined here so the model-level ``forward_embedding`` (and TorchScript)
        always resolves the call; atomic models without a fitting net (e.g. a
        pure tabulated pair potential) inherit this guard.
        """
        raise NotImplementedError(
            "forward_embedding is not supported for this atomic model."
        )

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: Optional["BaseAtomicModel"] = None,
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        remap_index, has_new_type = get_index_between_two_maps(self.type_map, type_map)
        self.type_map = type_map
        self.reinit_atom_exclude(
            map_atom_exclude_types(self.atom_exclude_types, remap_index)
        )
        self.reinit_pair_exclude(
            map_pair_exclude_types(self.pair_exclude_types, remap_index)
        )
        self.preset_out_bias = remap_preset_out_bias(self.preset_out_bias, remap_index)
        if has_new_type:
            extend_shape = [
                self.out_bias.shape[0],
                len(type_map),
                *list(self.out_bias.shape[2:]),
            ]
            extend_bias = torch.zeros(
                extend_shape, dtype=self.out_bias.dtype, device=self.out_bias.device
            )
            self.out_bias = torch.cat([self.out_bias, extend_bias], dim=1)
            extend_std = torch.ones(
                extend_shape, dtype=self.out_std.dtype, device=self.out_std.device
            )
            self.out_std = torch.cat([self.out_std, extend_std], dim=1)
        self.out_bias = self.out_bias[:, remap_index, :]
        self.out_std = self.out_std[:, remap_index, :]

    def serialize(self) -> dict:
        return {
            "type_map": self.type_map,
            "atom_exclude_types": self.atom_exclude_types,
            "pair_exclude_types": self.pair_exclude_types,
            "rcond": self.rcond,
            "preset_out_bias": self.preset_out_bias,
            "@variables": {
                "out_bias": to_numpy_array(self.out_bias),
                "out_std": to_numpy_array(self.out_std),
            },
        }

    @classmethod
    def deserialize(cls, data: dict) -> "BaseAtomicModel":
        data = data.copy()
        variables = data.pop("@variables", None)
        variables = (
            {"out_bias": None, "out_std": None} if variables is None else variables
        )
        obj = cls(**data)
        obj["out_bias"] = (
            to_torch_tensor(variables["out_bias"])
            if variables["out_bias"] is not None
            else obj._default_bias()
        )
        obj["out_std"] = (
            to_torch_tensor(variables["out_std"])
            if variables["out_std"] is not None
            else obj._default_std()
        )
        return obj

    def compute_or_load_stat(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: DPPath | None = None,
        compute_or_load_out_stat: bool = True,
        preset_observed_type: list[str] | None = None,
    ) -> NoReturn:
        """
        Compute or load the statistics parameters of the model,
        such as mean and standard deviation of descriptors or the energy bias of the fitting net.
        When `sampled` is provided, all the statistics parameters will be calculated (or re-calculated for update),
        and saved in the `stat_file_path`(s).
        When `sampled` is not provided, it will check the existence of `stat_file_path`(s)
        and load the calculated statistics parameters.

        Parameters
        ----------
        merged
            The lazy sampled function to get data frames from different data systems.
        stat_file_path
            The dictionary of paths to the statistics files.
        compute_or_load_out_stat : bool
            Whether to compute the output statistics.
            If False, it will only compute the input statistics (e.g. mean and standard deviation of descriptors).

        """
        raise NotImplementedError

    def compute_or_load_out_stat(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: DPPath | None = None,
    ) -> None:
        """
        Compute the output statistics (e.g. energy bias) for the fitting net from packed data.

        Parameters
        ----------
        merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `torch.Tensor`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        stat_file_path : Optional[DPPath]
            The path to the stat file.

        """
        self.change_out_bias(
            merged,
            stat_file_path=stat_file_path,
            bias_adjust_mode="set-by-statistic",
            observed_type=self.observed_type,
        )

    def apply_out_stat(
        self,
        ret: dict[str, torch.Tensor],
        atype: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply the stat to each atomic output.
        The developer may override the method to define how the bias is applied
        to the atomic output of the model.

        Parameters
        ----------
        ret
            The returned dict by the forward_atomic method
        atype
            The atom types. nf x nloc

        """
        out_bias, out_std = self._fetch_out_stat(self.bias_keys)
        for kk in self.bias_keys:
            # nf x nloc x odims, out_bias: ntypes x odims
            ret[kk] = ret[kk] + out_bias[kk][atype]
        return ret

    def change_out_bias(
        self,
        sample_merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: DPPath | None = None,
        bias_adjust_mode: str = "change-by-statistic",
        model_forward: Callable[..., dict[str, torch.Tensor]] | None = None,
        observed_type: list[str] | None = None,
        preset_out_bias: dict | None = None,
    ) -> None:
        """Change the output bias according to the input data and the pretrained model.

        Parameters
        ----------
        sample_merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `torch.Tensor`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        stat_file_path : Optional[DPPath]
            The path to the stat file.
        bias_adjust_mode : str
            The mode for changing output bias : ['change-by-statistic', 'set-by-statistic']
            'change-by-statistic' : perform predictions on labels of target dataset,
                    and do least square on the errors to obtain the target shift as bias.
            'set-by-statistic' : directly use the statistic output bias in the target dataset.
            An output assigned in `preset_out_bias` is fixed by the preset in both modes:
            every element in the data must be assigned, the assigned types take the
            preset value, and the types absent from the data keep zero
            ('set-by-statistic') or their stored bias ('change-by-statistic'); no
            statistics are computed, read or written for such an output, whose
            output std keeps its stored value.
        preset_out_bias : dict, optional
            An explicit downstream preset. Assigned outputs use this bias and
            skip fitting; other outputs fit residuals against the stored bias.
            The model preset is used when omitted, preserving training and
            fine-tuning behavior. Pass an empty dict to fit from the data
            without reapplying the model's stored preset.
            Before residual fitting, non-finite stored cells covered by the
            checkpoint preset are recovered; finite adjusted cells are retained.
        model_forward : Callable[..., dict[str, torch.Tensor]], optional
            Predictor of the complete atomic outputs used by 'change-by-statistic'.
            Defaults to the forward of this atomic model; a model that adds
            contributions on top of the atomic model passes its complete forward.
        observed_type : list[str], optional
            The elements that occur in the data; derived from the sample when
            not given.
        """
        if bias_adjust_mode not in ("change-by-statistic", "set-by-statistic"):
            raise RuntimeError("Unknown bias_adjust_mode mode: " + bias_adjust_mode)
        change = bias_adjust_mode == "change-by-statistic"
        preset = (
            normalize_preset_out_bias(preset_out_bias, self.type_map)
            if preset_out_bias is not None
            else self.preset_out_bias
        )
        distinguish_types = self.get_compute_stats_distinguish_types()
        check_preset_out_bias(preset, self.bias_keys, distinguish_types)
        sampled = sample_merged
        # A per-call override must not propagate a corrupt checkpoint baseline.
        if change and preset_out_bias is not None and self.preset_out_bias:
            recovered = recover_nonfinite_preset_bias(
                self.preset_out_bias,
                self.type_map,
                to_numpy_array(self.out_bias),
                self.bias_keys,
                [self.atomic_output_def()[kk].size for kk in self.bias_keys],
            )
            self._store_out_stat(
                {kk: to_torch_tensor(vv) for kk, vv in recovered.items()}
            )
        # === Step 1. Outputs fixed by the preset ===
        fitted_keys = self.bias_keys
        if preset:
            if observed_type is None:
                scanner = get_redu_stat_scanner(sample_merged)
                if scanner is not None:
                    from deepmd.dpmodel.stats.bias import (
                        observed_types_from_counts,
                    )

                    observed_type = observed_types_from_counts(
                        scanner.natoms_total(self.get_ntypes()), self.type_map
                    )
                else:
                    sampled = (
                        sample_merged() if callable(sample_merged) else sample_merged
                    )
                    observed_type = collect_observed_types(sampled, self.type_map)
            rows = preset_out_bias_rows(
                preset,
                self.type_map,
                observed_type,
                to_numpy_array(self.out_bias),
                self.bias_keys,
                [self.atomic_output_def()[kk].size for kk in self.bias_keys],
                keep_unassigned=change,
                excluded_types=self.atom_exclude_types,
            )
            self._store_out_stat({kk: to_torch_tensor(vv) for kk, vv in rows.items()})
            fitted_keys = [kk for kk in self.bias_keys if kk not in rows]
        if not fitted_keys:
            return
        # === Step 2. Outputs fitted from the data ===
        # The fitted statistics are absolute biases in 'set-by-statistic' mode and
        # shifts of the stored bias in 'change-by-statistic' mode.
        forward = None
        if change:
            forward = (
                self._get_forward_wrapper_func()
                if model_forward is None
                else model_forward
            )
        out_bias, out_std = compute_output_stats(
            sampled,
            self.get_ntypes(),
            keys=fitted_keys,
            stat_file_path=stat_file_path,
            model_forward=forward,
            rcond=self.rcond,
            stats_distinguish_types=distinguish_types,
            intensive=self.get_intensive(),
            atom_exclude_types=self.atom_exclude_types,
        )
        self._store_out_stat(out_bias, out_std, add=change)

    def compute_fitting_input_stat(
        self,
        sample_merged: Callable[[], list[dict]] | list[dict],
    ) -> None:
        """Compute the input statistics (e.g. mean and stddev) for the atomic model from packed data.

        Parameters
        ----------
        sample_merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `torch.Tensor`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        """
        pass

    def _get_forward_wrapper_func(
        self,
    ) -> Callable[..., dict[str, torch.Tensor]]:
        """Get a forward wrapper of the atomic model for output bias calculation."""

        def model_forward(
            coord: torch.Tensor,
            atype: torch.Tensor,
            box: torch.Tensor | None,
            fparam: torch.Tensor | None = None,
            aparam: torch.Tensor | None = None,
            charge_spin: torch.Tensor | None = None,
            spin: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            del spin
            with (
                torch.no_grad()
            ):  # it's essential for pure torch forward function to use auto_batchsize
                (
                    extended_coord,
                    extended_atype,
                    mapping,
                    nlist,
                ) = extend_input_and_build_neighbor_list(
                    coord,
                    atype,
                    self.get_rcut(),
                    self.get_sel(),
                    mixed_types=self.mixed_types(),
                    box=box,
                )
                if charge_spin is not None and not isinstance(
                    charge_spin, torch.Tensor
                ):
                    charge_spin = to_torch_tensor(charge_spin)
                atomic_ret = self.forward_common_atomic(
                    extended_coord,
                    extended_atype,
                    nlist,
                    mapping=mapping,
                    fparam=fparam,
                    aparam=aparam,
                    charge_spin=charge_spin,
                )
                return {kk: vv.detach() for kk, vv in atomic_ret.items()}

        return model_forward

    def _default_bias(self) -> torch.Tensor:
        ntypes = self.get_ntypes()
        return torch.zeros(
            [self.n_out, ntypes, self.max_out_size], dtype=dtype, device=env.DEVICE
        )

    def _default_std(self) -> torch.Tensor:
        ntypes = self.get_ntypes()
        return torch.ones(
            [self.n_out, ntypes, self.max_out_size], dtype=dtype, device=env.DEVICE
        )

    def _varsize(
        self,
        shape: list[int],
    ) -> int:
        output_size = 1
        len_shape = len(shape)
        for i in range(len_shape):
            output_size *= shape[i]
        return output_size

    def _get_bias_index(
        self,
        kk: str,
    ) -> int:
        res: list[int] = []
        for i, e in enumerate(self.bias_keys):
            if e == kk:
                res.append(i)
        assert len(res) == 1
        return res[0]

    def _store_out_stat(
        self,
        out_bias: dict[str, torch.Tensor],
        out_std: dict[str, torch.Tensor] | None = None,
        add: bool = False,
    ) -> None:
        """Store the output bias, and the output std when given, into the model."""
        ntypes = self.get_ntypes()
        out_bias_data = torch.clone(self.out_bias)
        out_std_data = torch.clone(self.out_std)
        for kk in out_bias.keys():
            idx = self._get_bias_index(kk)
            size = self._varsize(self.atomic_output_def()[kk].shape)
            if not add:
                out_bias_data[idx, :, :size] = out_bias[kk].view(ntypes, size)
            else:
                out_bias_data[idx, :, :size] += out_bias[kk].view(ntypes, size)
            if out_std is not None:
                out_std_data[idx, :, :size] = out_std[kk].view(ntypes, size)
        self.out_bias.copy_(out_bias_data)
        self.out_std.copy_(out_std_data)

    def _fetch_out_stat(
        self,
        keys: list[str],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        ret_bias = {}
        ret_std = {}
        ntypes = self.get_ntypes()
        for kk in keys:
            idx = self._get_bias_index(kk)
            isize = self._varsize(self.atomic_output_def()[kk].shape)
            ret_bias[kk] = self.out_bias[idx, :, :isize].view(
                [ntypes] + list(self.atomic_output_def()[kk].shape)  # noqa: RUF005
            )
            ret_std[kk] = self.out_std[idx, :, :isize].view(
                [ntypes] + list(self.atomic_output_def()[kk].shape)  # noqa: RUF005
            )
        return ret_bias, ret_std
