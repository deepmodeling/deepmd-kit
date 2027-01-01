# SPDX-License-Identifier: LGPL-3.0-or-later
"""Magnetic activity, energy and response on physical atoms."""

from typing import (
    Any,
    Self,
)

from deepmd.dpmodel.composition.models.energy import (
    MagneticEnergyOutput,
)
from deepmd.dpmodel.composition.models.spin_types import (
    Spin,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)


class NativeSpinModelBase(MagneticEnergyOutput):
    """Condition the descriptor on real atomic moments without virtual sites.

    The physical atom types, neighborhood and ownership stay unchanged.
    Magnetic forces are derivatives of the same complete energy as the
    Cartesian response.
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
        atomic = BaseAtomicModel.deserialize(data)
        return cls(atomic_model_=atomic, spin=spin)
