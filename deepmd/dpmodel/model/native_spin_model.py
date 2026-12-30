# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin model factory (``make_native_spin_model``) and its concrete
energy-model instantiation (``NativeSpinEnergyModel``).
"""

from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)
from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    translate_output,
)
from deepmd.dpmodel.spin import (
    Spin,
)


class NativeSpinModelKind:
    """Marker base identifying classes produced by ``make_native_spin_model``.

    Each backend instantiates the factory on its OWN standard model class,
    so the concrete classes (e.g. dpmodel's and pt_expt's
    ``NativeSpinEnergyModel``) are parallel products with NO subclass
    relation between them -- an ``isinstance`` against one backend's
    concrete class is silently dead in the other. Backend seams that need a
    cross-backend family test check against this shared marker instead. The
    with-comm freeze gate is one such seam: the graph lower of a native-spin
    model runs its cross-rank exchange in the main program, so a native-spin
    archive never carries the nested with-comm artifact.
    """


def make_native_spin_model(T_Model: type) -> type:
    """Make a native-spin model class from a standard model class.

    The native scheme conditions the descriptor on time-even contractions
    of per-atom moments and obtains the magnetic force as the negative spin
    gradient of the energy. No virtual atoms are created
    (unlike :class:`~deepmd.dpmodel.model.spin_model.SpinModel`), so the
    neighbor list, type map and selection stay at the real-system sizes.

    Mirrors :func:`~deepmd.dpmodel.model.make_model.make_model`'s
    class-factory pattern: the produced class subclasses ``T_Model`` (is-a),
    serializes as the parent's flat dict plus a ``spin`` field under wire
    type ``"native_spin"``, and is meant to be registered in each backend's
    ``BaseModel`` plugin registry so ``deserialize`` dispatch stays
    backend-aware. Eligibility of a backbone is the
    ``descriptor.supports_native_spin()`` capability, checked by the config
    builders -- the factory itself is descriptor-agnostic.

    Parameters
    ----------
    T_Model : type
        The standard model class to derive from (e.g. the backend's
        ``EnergyModel``).

    Returns
    -------
    type
        The derived native-spin model class.
    """

    class NSM(T_Model, NativeSpinModelKind):
        """Native-spin variant of ``T_Model`` (see ``make_native_spin_model``)."""

        CONFIG_DERIVED_ARRAYS = ("spin_mask",)
        _backbone_model_registry = T_Model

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
            self.spin_mask = spin.get_spin_mask()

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
            source = self.get_type_map()
            super().change_type_map(type_map, model_with_new_type_stat)
            indices = [source.index(name) for name in type_map]
            scale = self.spin.virtual_scale
            self._set_spin(
                Spin(
                    use_spin=self.spin.use_spin[indices].tolist(),
                    virtual_scale=None if scale is None else scale[indices].tolist(),
                    allow_missing_label=self.spin.allow_missing_label,
                )
            )

        @staticmethod
        def has_spin() -> bool:
            """Returns whether it has spin input and output."""
            return True

        def model_output_def(self) -> ModelOutputDef:
            """Get the spin-aware output def for the model."""
            atomic_output_def = self.atomic_output_def().copy()
            atomic_output_def["energy"].magnetic = True
            return ModelOutputDef(atomic_output_def)

        def _spin_active_mask(self, atype: np.ndarray) -> np.ndarray:
            """Single owner of ``mask_mag``: ``(N|nf,nloc, 1)`` bool, True
            where the atom type carries spin. Array-api compatible; reused by
            the eager and graph-export translations.
            """
            xp = array_api_compat.array_namespace(atype)
            real_atom = atype >= 0
            safe_atype = xp.where(real_atom, atype, xp.zeros_like(atype))
            spin_mask = xp.asarray(
                self.spin_mask,
                device=array_api_compat.device(atype),
            )
            spin_active = (
                xp.reshape(
                    xp.take(spin_mask, xp.reshape(safe_atype, (-1,)), axis=0),
                    atype.shape,
                )
                > 0
            )
            return xp.logical_and(spin_active, real_atom)[..., None]

        def _translate_eager_call(
            self,
            model_ret: dict[str, np.ndarray],
            atype: np.ndarray,
            do_atomic_virial: bool = False,
            *,
            request: frozenset[str] | None = None,
        ) -> dict[str, np.ndarray | None]:
            """Supply the activity mask for the requested native-spin outputs."""
            mask = (
                self._spin_active_mask(atype)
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
            coord: np.ndarray,
            atype: np.ndarray,
            spin: np.ndarray,
            box: np.ndarray | None = None,
            fparam: np.ndarray | None = None,
            aparam: np.ndarray | None = None,
            do_atomic_virial: bool = False,
            charge_spin: np.ndarray | None = None,
        ) -> dict[str, np.ndarray]:
            """Return native-spin model predictions with translated public keys.

            Parameters
            ----------
            coord
                The coordinates of the atoms. shape: nf x (nloc x 3)
            atype
                The type of atoms. shape: nf x nloc
            spin
                The per-local-atom spin. shape: nf x (nloc x 3)
            box
                The simulation box. shape: nf x 9
            fparam
                frame parameter. nf x ndf
            aparam
                atomic parameter. nf x nloc x nda
            do_atomic_virial
                If set, request the per-atom virial (``atom_virial`` key).
                The energy-only dpmodel backend produces no derivatives, so
                the value is ``None`` here (same as ``force``/``virial``);
                the pt_expt subclass fills it with a real autograd tensor.
            charge_spin
                Frame-level charge/spin FiLM conditioning, shape
                nf x dim_chg_spin (only consumed when the descriptor
                declares ``add_chg_spin_ebd``).

            Returns
            -------
            ret_dict
                The result dict with translated keys: ``atom_energy``,
                ``energy``, ``mask_mag``, plus
                ``force``/``force_mag``/``virial`` (and ``atom_virial`` when
                ``do_atomic_virial``) as ``None`` placeholders when the
                backend produces no derivatives (dpmodel; the pt_expt
                subclass produces real autograd tensors).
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
            )
            return self._translate_eager_call(
                model_ret, atype, do_atomic_virial=do_atomic_virial
            )

        def serialize(self) -> dict:
            data = super().serialize()
            # The backbone's own wire type would be lost under "native_spin";
            # keep it so deserialize can rebuild the RIGHT backbone.  It is
            # not always "standard": with analytical bridging the backbone is
            # a composition ("linear"), whose dict has a different shape and
            # @version.
            data["backbone_type"] = data.get("type", "standard")
            data["type"] = "native_spin"
            data["spin"] = self.spin.serialize()
            return data

        @classmethod
        def deserialize(cls, data: dict) -> "NSM":
            data = data.copy()
            data.pop("type", None)
            spin = Spin.deserialize(data.pop("spin"))
            # make_model flat shape: the remaining dict IS the backbone
            # (atomic) dict -- its @class/@version belong to the backbone's
            # deserialize and must stay.  Archives written before
            # ``backbone_type`` existed are all plain standard models.
            backbone_type = data.pop("backbone_type", "standard")
            data["type"] = backbone_type
            backbone_cls = (
                T_Model
                if backbone_type == "standard"
                else cls._backbone_model_registry.get_class_by_type(backbone_type)
            )
            backbone = backbone_cls.deserialize(data)
            return cls(atomic_model_=backbone.atomic_model, spin=spin)

    return NSM


@BaseModel.register("native_spin")
class NativeSpinEnergyModel(make_native_spin_model(EnergyModel)):
    """Evaluate the native-spin energy and spin activity on physical atoms.

    The descriptor requires every neighbor inside its cutoff. NumPy returns
    the atomic and total energy and a magnetic activity mask. Derivatives
    remain unset until evaluated by a differentiable backend.
    """
