# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin energies and magnetic forces through JAX autodifferentiation."""

from deepmd.dpmodel.model.native_spin_model import (
    make_native_spin_model,
)
from deepmd.dpmodel.output_def import (
    translate_output,
)
from deepmd.jax.env import (
    jnp,
)
from deepmd.jax.model.base_model import (
    BaseModel,
)
from deepmd.jax.model.dp_model import (
    EnergyModel,
)


@BaseModel.register("native_spin")
class NativeSpinEnergyModel(make_native_spin_model(EnergyModel)):
    _backbone_model_registry = BaseModel

    def call_lower(
        self,
        extended_coord: jnp.ndarray,
        extended_atype: jnp.ndarray,
        nlist: jnp.ndarray,
        mapping: jnp.ndarray | None = None,
        fparam: jnp.ndarray | None = None,
        aparam: jnp.ndarray | None = None,
        do_atomic_virial: bool = False,
        charge_spin: jnp.ndarray | None = None,
        spin: jnp.ndarray | None = None,
    ) -> dict[str, jnp.ndarray]:
        """Evaluate extended coordinates with public force and magnetic keys."""
        result = self.call_common_lower(
            extended_coord,
            extended_atype,
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            spin=spin,
        )
        return translate_output(
            self.model_output_def(),
            result,
            self.output_kind,
            local=False,
            do_atomic_virial=do_atomic_virial,
            mask_mag=result["mask_mag"],
        )
