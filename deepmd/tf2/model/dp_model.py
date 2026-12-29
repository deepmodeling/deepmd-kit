# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

from deepmd.dpmodel import model as dpmodel
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.tf2.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.tf2.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.tf2.common import (
    tf2_module,
    to_tensorflow_array,
    unwrap_value,
    wrap_value,
)
from deepmd.tf2.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.tf2.env import (
    stop_gradient,
    tf,
    xp,
)
from deepmd.tf2.model.base_model import (
    BaseModel,
    forward_common_atomic,
)
from deepmd.tf2.model.make_model import (
    model_call_from_call_lower as tf2_model_call_from_call_lower,
)
from deepmd.tf2.utils.jit import (
    default_jit_compile,
)


class _TF2Model:
    """Evaluate a bounded neighbor list using TensorFlow gradient tapes."""

    _descriptor_base = BaseDescriptor
    _compiled_lower = None

    def call_common(
        self,
        coord: xp.ndarray,
        atype: xp.ndarray,
        box: xp.ndarray | None = None,
        fparam: xp.ndarray | None = None,
        aparam: xp.ndarray | None = None,
        do_atomic_virial: bool = False,
        do_deriv_c: bool = True,
        coord_corr_for_virial: xp.ndarray | None = None,
        charge_spin: xp.ndarray | None = None,
        neighbor_list: NeighborList | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, xp.ndarray]:
        # The public model filters its outputs after the TensorFlow call.
        del request
        cc, bb, fp, ap, cs, _, input_prec = self._input_type_cast(
            to_tensorflow_array(coord),
            box=to_tensorflow_array(box),
            fparam=to_tensorflow_array(fparam),
            aparam=to_tensorflow_array(aparam),
            charge_spin=to_tensorflow_array(charge_spin),
        )
        model_predict = tf2_model_call_from_call_lower(
            call_lower=self.call_common_lower,
            rcut=self.get_rcut(),
            sel=self.get_sel(),
            mixed_types=self.mixed_types(),
            model_output_def=self.model_output_def(),
            coord=cc,
            atype=to_tensorflow_array(atype),
            box=bb,
            fparam=fp,
            aparam=ap,
            do_atomic_virial=do_atomic_virial,
            do_deriv_c=do_deriv_c,
            coord_corr_for_virial=to_tensorflow_array(coord_corr_for_virial),
            charge_spin=cs,
            neighbor_list=neighbor_list,
            pair_excl=self.atomic_model.pair_excl,
            pass_lower_kwargs=True,
        )
        return self._output_type_cast(model_predict, input_prec)

    def call_common_lower(
        self,
        extended_coord: xp.ndarray,
        extended_atype: xp.ndarray,
        nlist: xp.ndarray,
        mapping: xp.ndarray | None = None,
        fparam: xp.ndarray | None = None,
        aparam: xp.ndarray | None = None,
        do_atomic_virial: bool = False,
        do_deriv_c: bool = True,
        extended_coord_corr: xp.ndarray | None = None,
        comm_dict: dict | None = None,
        charge_spin: xp.ndarray | None = None,
        nlist_is_formatted: bool = False,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, xp.ndarray]:
        del request
        if nlist_is_formatted:
            lower = self._compiled_lower or self._call_common_lower_formatted
            return wrap_value(
                lower(
                    extended_coord,
                    extended_atype,
                    nlist,
                    mapping=mapping,
                    fparam=fparam,
                    aparam=aparam,
                    do_atomic_virial=do_atomic_virial,
                    do_deriv_c=do_deriv_c,
                    extended_coord_corr=extended_coord_corr,
                    comm_dict=comm_dict,
                    charge_spin=charge_spin,
                )
            )
        return super().call_common_lower(
            to_tensorflow_array(extended_coord),
            to_tensorflow_array(extended_atype),
            to_tensorflow_array(nlist),
            mapping=to_tensorflow_array(mapping),
            fparam=to_tensorflow_array(fparam),
            aparam=to_tensorflow_array(aparam),
            do_atomic_virial=do_atomic_virial,
            extended_coord_corr=to_tensorflow_array(extended_coord_corr),
            comm_dict=comm_dict,
            charge_spin=to_tensorflow_array(charge_spin),
        )

    def _call_common_lower_formatted(
        self,
        extended_coord: xp.ndarray,
        extended_atype: xp.ndarray,
        nlist: xp.ndarray,
        mapping: xp.ndarray | None = None,
        fparam: xp.ndarray | None = None,
        aparam: xp.ndarray | None = None,
        do_atomic_virial: bool = False,
        do_deriv_c: bool = True,
        extended_coord_corr: xp.ndarray | None = None,
        comm_dict: dict | None = None,
        charge_spin: xp.ndarray | None = None,
    ) -> dict[str, tf.Tensor]:
        del comm_dict  # tf2 path has no MPI ghost exchange
        extended_coord = to_tensorflow_array(extended_coord)
        extended_atype = to_tensorflow_array(extended_atype)
        nlist = to_tensorflow_array(nlist)
        nframes, _nall = extended_atype.shape[:2]
        extended_coord = xp.reshape(extended_coord, (nframes, -1, 3))
        # ``_input_type_cast`` returns a ``spin`` slot (native-spin graph
        # route); tf2 has no spin lower, so it is discarded.
        cc_ext, _, fp, ap, cs, _, input_prec = self._input_type_cast(
            extended_coord,
            fparam=to_tensorflow_array(fparam),
            aparam=to_tensorflow_array(aparam),
            charge_spin=to_tensorflow_array(charge_spin),
        )
        model_predict = self.forward_common_atomic(
            cc_ext,
            extended_atype,
            nlist,
            mapping=to_tensorflow_array(mapping),
            fparam=fp,
            aparam=ap,
            do_atomic_virial=do_atomic_virial,
            do_deriv_c=do_deriv_c,
            extended_coord_corr=to_tensorflow_array(extended_coord_corr),
            charge_spin=cs,
        )
        return unwrap_value(self._output_type_cast(model_predict, input_prec))

    def forward_common_atomic(
        self,
        extended_coord: xp.ndarray,
        extended_atype: xp.ndarray,
        nlist: xp.ndarray,
        mapping: xp.ndarray | None = None,
        fparam: xp.ndarray | None = None,
        aparam: xp.ndarray | None = None,
        do_atomic_virial: bool = False,
        do_deriv_c: bool = True,
        extended_coord_corr: xp.ndarray | None = None,
        comm_dict: dict | None = None,
        charge_spin: xp.ndarray | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, xp.ndarray]:
        del comm_dict, request
        return forward_common_atomic(
            self,
            extended_coord,
            extended_atype,
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            do_deriv_c=do_deriv_c,
            extended_coord_corr=extended_coord_corr,
            charge_spin=charge_spin,
        )

    def format_nlist(
        self,
        extended_coord: xp.ndarray,
        extended_atype: xp.ndarray,
        nlist: xp.ndarray,
        extra_nlist_sort: bool = False,
    ) -> xp.ndarray:
        return super().format_nlist(
            stop_gradient(extended_coord),
            extended_atype,
            nlist,
            extra_nlist_sort=extra_nlist_sort,
        )


class _StandardModel(_TF2Model):
    """Standard learned models support XLA on the preformatted lower call."""

    atomic_model_cls = DPAtomicModel

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.set_enable_compile(default_jit_compile())

    def set_enable_compile(self, enable_compile: bool) -> None:
        """Enable or disable XLA compilation for the formatted lower path."""
        if enable_compile:
            self._compiled_lower = tf.function(
                self._call_common_lower_formatted,
                reduce_retracing=True,
                jit_compile=True,
            )
        else:
            self._compiled_lower = None


@BaseModel.register("ener")
@tf2_module
class EnergyModel(_StandardModel, dpmodel.EnergyModel):
    pass


@BaseModel.register("dos")
@tf2_module
class DOSModel(_StandardModel, dpmodel.DOSModel):
    pass


@BaseModel.register("dipole")
@tf2_module
class DipoleModel(_StandardModel, dpmodel.DipoleModel):
    pass


@BaseModel.register("polar")
@tf2_module
class PolarModel(_StandardModel, dpmodel.PolarModel):
    pass


@BaseModel.register("property")
@tf2_module
class PropertyModel(_StandardModel, dpmodel.PropertyModel):
    pass


@BaseModel.register("zbl")
@tf2_module
class DPZBLModel(_TF2Model, dpmodel.DPZBLModel):
    atomic_model_cls = DPZBLLinearEnergyAtomicModel
