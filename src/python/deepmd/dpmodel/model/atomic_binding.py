# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atomic model state and input precision shared by NumPy and PyTorch."""

from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    Any,
    Self,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.atomic_model.base_atomic_model import (
    BaseAtomicModel,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.binding import (
    set_module,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableCategory,
)
from deepmd.dpmodel.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    RESERVED_PRECISION_DICT,
    coordinate_dtype,
    get_xp_precision,
)
from deepmd.files.paths import (
    DPPath,
)


class AtomicModelBinding:
    """Manage atomic model state, statistics, precision and output definitions.

    The class binding supplies the backend implementation for construction
    and deserialization. Compositions may instead supply a live instance.
    """

    atomic_model_cls: type[BaseAtomicModel]
    global_np_float_precision = GLOBAL_NP_FLOAT_PRECISION
    global_ener_float_precision = GLOBAL_ENER_FLOAT_PRECISION

    def __init__(
        self,
        *args: Any,
        atomic_model_: BaseAtomicModel | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_def_script = ""
        self.min_nbor_dist = None
        if atomic_model_ is None:
            atomic_model_ = self.atomic_model_cls(*args, **kwargs)
        set_module(self, "atomic_model", atomic_model_)

    def model_output_def(self) -> ModelOutputDef:
        """Derive frame quantities and responses from the atomic outputs."""
        return ModelOutputDef(self.atomic_output_def())

    def model_output_type(self) -> list[str]:
        """Return direct output names, including the declared validity masks."""
        return [
            name
            for name, field in self.model_output_def().items()
            if field.category == OutputVariableCategory.OUT
        ]

    def enable_compression(
        self,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Resolve the tabulation domain before compressing the embeddings.

        Set the minimum neighbor distance before compression unless every
        component uses a fixed tabulation domain.
        """
        minimum = self.get_min_nbor_dist()
        if minimum is None:
            if self.compression_needs_min_nbor_dist():
                raise ValueError(
                    "Set model.min_nbor_dist to the minimum neighbor distance "
                    "in the training data before enabling compression."
                )
            # Fixed-domain tables ignore the distance argument.
            minimum = 0.0
        self.atomic_model.enable_compression(
            minimum,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )

    def compression_needs_min_nbor_dist(self) -> bool:
        """Whether any component requires the training set's minimum distance."""
        return bool(self.atomic_model.compression_needs_min_nbor_dist())

    def get_out_bias(self) -> Array:
        """Get the output bias."""
        return self.atomic_model.get_out_bias()

    def get_observed_type_list(self) -> list[str]:
        """Estimate observed elements when observation metadata is unavailable.

        Include a type if any absolute component of its first output bias
        exceeds 1e-6. A zero fitted bias can hide an observed element, and
        a nonzero preset can include an element absent from the samples.
        """
        type_map = self.get_type_map()
        out_bias = self.get_out_bias()[0]
        assert out_bias is not None, "No out_bias found in the model."
        assert out_bias.ndim == 2, "The supported out_bias should be a 2D array."
        assert out_bias.shape[0] == len(type_map), (
            "The out_bias shape does not match the type_map length."
        )
        xp = array_api_compat.array_namespace(out_bias)
        bias_mask = xp.any(xp.abs(out_bias) > 1e-6, axis=-1)
        return [type_map[i] for i in range(len(type_map)) if bias_mask[i]]

    def set_out_bias(self, out_bias: Array) -> None:
        """Set the output bias."""
        self.atomic_model.set_out_bias(out_bias)

    def change_out_bias(
        self,
        merged: Any,
        bias_adjust_mode: str = "change-by-statistic",
        preset_out_bias: dict | None = None,
        *,
        atomic_forward: Callable[..., dict[str, Array]] | None = None,
    ) -> None:
        """Change the output bias according to the input data and the pretrained model.

        Parameters
        ----------
        merged
            The merged data samples.
        bias_adjust_mode : str
            The mode for changing output bias:
            'change-by-statistic' or 'set-by-statistic'.
        preset_out_bias : dict, optional
            Per-call preset override. Omit to use the configured preset;
            pass an empty dict to fit without fixing preset outputs.
            Non-finite stored cells covered by the checkpoint preset are
            recovered before residual fitting; finite values are retained.
        atomic_forward
            Prediction on the label axis when an enclosing model transforms
            the physical inputs before calling this backbone.
        """
        if atomic_forward is None:
            atomic_forward = partial(
                self.atomic_model._predict_for_bias,
                bounded_neighbors=model_uses_bounded_neighbors(self),
            )
        self.atomic_model.change_out_bias(
            merged,
            bias_adjust_mode=bias_adjust_mode,
            preset_out_bias=preset_out_bias,
            atomic_forward=atomic_forward,
        )

    def _input_type_cast(
        self,
        coord: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
    ) -> tuple[
        Array,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
        Any,
    ]:
        """Align continuous inputs before converting them to model precision."""
        xp = array_api_compat.array_namespace(coord)
        input_dtype = coordinate_dtype(xp, coord.dtype)
        global_dtype = get_xp_precision(
            xp, RESERVED_PRECISION_DICT[self.global_np_float_precision]
        )

        def cast(value: Array | None) -> Array | None:
            if value is None:
                return None
            aligned = xp.astype(value, input_dtype, copy=False)
            return xp.astype(aligned, global_dtype, copy=False)

        return (
            xp.astype(coord, global_dtype, copy=False),
            cast(box),
            cast(fparam),
            cast(aparam),
            cast(charge_spin),
            cast(spin),
            input_dtype,
        )

    def _output_type_cast(
        self,
        model_ret: dict[str, Array | None],
        input_prec: Any,
    ) -> dict[str, Array | None]:
        """Cast reduced outputs to energy precision.

        Other continuous outputs follow the input precision. Masks and
        integer fields retain their own dtypes.
        """
        first = next((value for value in model_ret.values() if value is not None), None)
        if first is None:
            return model_ret
        xp = array_api_compat.array_namespace(first)
        global_dtype = get_xp_precision(
            xp, RESERVED_PRECISION_DICT[self.global_np_float_precision]
        )
        ener_dtype = get_xp_precision(
            xp, RESERVED_PRECISION_DICT[self.global_ener_float_precision]
        )
        # On-demand derivatives can be absent from the static definition.
        # Only reductions use the energy accumulation precision.
        output_def = self.model_output_def()
        for name, value in model_ret.items():
            if value is None:
                continue
            field = output_def.get(name)
            if field is not None and field.is_reduced():
                model_ret[name] = xp.astype(value, ener_dtype, copy=False)
            elif input_prec != global_dtype and xp.isdtype(
                value.dtype, "real floating"
            ):
                model_ret[name] = xp.astype(value, input_prec, copy=False)
        return model_ret

    def do_grad_r(
        self,
        var_name: str | None = None,
    ) -> bool:
        """Return whether the named field or any field has coordinate derivatives."""
        return self.atomic_model.do_grad_r(var_name)

    def do_grad_c(
        self,
        var_name: str | None = None,
    ) -> bool:
        """Return whether the named field or any field has strain derivatives."""
        return self.atomic_model.do_grad_c(var_name)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Reorder type-dependent data by element.

        Descriptors that accept additional elements can use the supplied
        model's statistics for the corresponding rows.
        """
        self.atomic_model.change_type_map(
            type_map=type_map,
            model_with_new_type_stat=model_with_new_type_stat.atomic_model
            if model_with_new_type_stat is not None
            else None,
        )

    def serialize(self) -> dict:
        return self.atomic_model.serialize()

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        return cls(atomic_model_=cls.atomic_model_cls.deserialize(data))

    def set_case_embd(self, case_idx: int) -> None:
        self.atomic_model.set_case_embd(case_idx)

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return self.atomic_model.get_dim_fparam()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return self.atomic_model.get_dim_aparam()

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return self.atomic_model.has_default_fparam()

    def get_default_fparam(self) -> list[float] | None:
        """Get the default frame parameters."""
        return self.atomic_model.get_default_fparam()

    @property
    def fixed_charge_spin(self) -> tuple[float, float] | None:
        """Frame condition shared by all consumers, including untabulated terms."""
        return self.atomic_model.fixed_charge_spin

    @fixed_charge_spin.setter
    def fixed_charge_spin(self, value: tuple[float, float] | None) -> None:
        self.atomic_model.fixed_charge_spin = value

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return self.atomic_model.has_chg_spin_ebd()

    def get_dim_chg_spin(self) -> int:
        """Get the dimension of charge_spin input."""
        return self.atomic_model.get_dim_chg_spin()

    def get_default_chg_spin(self) -> list[float] | None:
        """Get the default charge_spin values."""
        return self.atomic_model.get_default_chg_spin()

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.atomic_model.get_sel_type()

    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).

        If False, the shape is (nframes, nloc, ndim).
        """
        return self.atomic_model.is_aparam_nall()

    def get_dp_atomic_model(self) -> DPAtomicModel | None:
        """Return a single learned atomic model, or None for a composition."""
        if isinstance(self.atomic_model, DPAtomicModel):
            return self.atomic_model
        return None

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.atomic_model.get_rcut()

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.atomic_model.get_type_map()

    def get_nsel(self) -> int:
        """Return the configured neighbor capacity per center.

        Full-neighborhood models can use this value for normalization
        without limiting the number of contributing neighbors.
        """
        return self.atomic_model.get_nsel()

    def get_sel(self) -> list[int]:
        """Return per-species capacities or one shared capacity for mixed types."""
        return self.atomic_model.get_sel()

    def mixed_types(self) -> bool:
        """Return whether all neighbor species share the same slots."""
        return self.atomic_model.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the model has message passing."""
        return self.atomic_model.has_message_passing()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Return whether bounded neighbors must be ordered by distance."""
        return self.atomic_model.need_sorted_nlist_for_lower()

    def atomic_output_def(self) -> FittingOutputDef:
        """Return the calibrated fields and atom masks before reduction."""
        return self.atomic_model.atomic_output_def()

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference of the atomic model into its fitting bias."""
        self.atomic_model.fold_vacuum_reference()

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], Any],
        stat_file_path: DPPath | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute or load the statistics parameters of the model.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different
            data systems.
        stat_file_path
            The path to the stat file.
        preset_observed_type
            User-specified observed types that take highest priority.
        """
        self.atomic_model.compute_or_load_stat(
            sampled_func, stat_file_path, preset_observed_type=preset_observed_type
        )

    def get_model_def_script(self) -> str:
        """Get the model definition script."""
        return self.model_def_script

    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum distance between two atoms."""
        return self.min_nbor_dist

    def get_ntypes(self) -> int:
        """Get the number of types."""
        return len(self.get_type_map())
