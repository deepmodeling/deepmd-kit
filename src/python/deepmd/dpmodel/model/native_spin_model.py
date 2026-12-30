# SPDX-License-Identifier: LGPL-3.0-or-later
"""Magnetic activity, energy and response on physical atoms."""

from typing import (
    Any,
    Self,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.atomic_model import (
    BaseAtomicModel,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
    MagneticEnergyOutput,
)
from deepmd.dpmodel.output_def import (
    translate_output,
)
from deepmd.dpmodel.spin import (
    Spin,
)


class NativeSpinModelBase(MagneticEnergyOutput):
    """Condition the descriptor on real atomic moments without virtual sites.

    The physical atom types, neighborhood and ownership stay unchanged.
    Magnetic forces are derivatives of the same complete energy as the
    Cartesian response. Both array and differentiable models use this
    definition and record format.
    """

    def __init__(self, *args: Any, spin: Spin, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.atomic_model.has_long_range():
            raise NotImplementedError(
                "native spin is not supported for a model with a long-range module"
            )
        self._set_spin(spin)

    def _set_spin(self, spin: Spin) -> None:
        """Bind the magnetic mask and serialized settings to one type order."""
        self.spin = spin
        self.ntypes_real = spin.ntypes_real
        set_buffer(self, "spin_mask", spin.get_spin_mask(), persistent=False)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Select the same magnetic species as the remapped atomic model.

        Parameters
        ----------
        type_map
            A permutation or subset of the model's elements.
        model_with_new_type_stat
            Optional statistics source for the atomic model.
        """
        spin = self.spin.remap(self.get_type_map(), type_map)
        super().change_type_map(type_map, model_with_new_type_stat)
        self._set_spin(spin)

    def _translate_eager_call(
        self,
        model_ret: dict[str, Array | None],
        atype: Array,
        do_atomic_virial: bool = False,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array | None]:
        """Supply the activity mask for the requested native-spin outputs."""
        mask = (
            self.magnetic_mask(atype)
            if request is None or "mask_mag" in request
            else None
        )
        return translate_output(
            self.model_output_def(),
            model_ret,
            self.output_kind,
            do_atomic_virial=do_atomic_virial,
            mask_mag=mask,
            request=request,
        )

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
    ) -> dict[str, Array | None]:
        """Evaluate positions and magnetic moments with shape (nf, nloc, 3).

        Each spin belongs to a physical atom. Its negative energy gradient
        gives the magnetic force. The optional frame condition is independent
        of the per-atom moments. NumPy leaves response fields unset.
        """
        model_ret = self.call_common(
            coord,
            atype,
            box=box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            spin=spin,
            charge_spin=charge_spin,
            request=request,
        )
        return self._translate_eager_call(
            model_ret, atype, do_atomic_virial=do_atomic_virial, request=request
        )

    def serialize(self) -> dict:
        data = super().serialize()
        # The flat record shares its schema and version with its atomic
        # backbone, which can be a linear composition.
        data["backbone_type"] = data.get("type", "standard")
        data["type"] = "native_spin"
        data["spin"] = self.spin.serialize()
        return data

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        """Restore either a single atomic term or a composition from the flat record."""
        data = data.copy()
        spin = Spin.deserialize(data.pop("spin"))
        data["type"] = data.pop("backbone_type", "standard")
        atomic = cls._atomic_base.deserialize(data)
        return cls(atomic_model_=atomic, spin=spin)


@BaseModel.register("native_spin")
class NativeSpinEnergyModel(NativeSpinModelBase, EnergyModel):
    """Evaluate the native-spin energy and spin activity on physical atoms.

    The descriptor requires every neighbor inside its cutoff. NumPy returns
    the atomic and total energy and a magnetic activity mask. Derivatives
    remain unset until evaluated by a differentiable backend.
    """

    _atomic_base = BaseAtomicModel
