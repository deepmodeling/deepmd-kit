# SPDX-License-Identifier: LGPL-3.0-or-later
import deepmd.jax.descriptor as _jax_descriptor  # noqa: F401
import deepmd.jax.fitting.fitting as _jax_fitting  # noqa: F401
import deepmd.jax.utils.exclude_mask as _jax_exclude_mask  # noqa: F401
from deepmd.dpmodel.atomic_model.dp_atomic_model import DPAtomicModel as DPAtomicModelDP
from deepmd.jax.common import (
    flax_module,
)
from deepmd.jax.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.jax.env import (
    jax,
    jnp,
)
from deepmd.jax.fitting.base_fitting import (
    BaseFitting,
)


@flax_module
class DPAtomicModel(DPAtomicModelDP):
    """Bind learned atomic outputs to the JAX registries and NNX state."""

    base_descriptor_cls = BaseDescriptor
    base_fitting_cls = BaseFitting
    base_long_range_cls = None

    def forward_common_atomic(
        self,
        extended_coord: jnp.ndarray,
        extended_atype: jnp.ndarray,
        nlist: jnp.ndarray,
        mapping: jnp.ndarray | None = None,
        fparam: jnp.ndarray | None = None,
        aparam: jnp.ndarray | None = None,
        comm_dict: dict | None = None,
        charge_spin: jnp.ndarray | None = None,
    ) -> dict[str, jnp.ndarray]:
        del comm_dict  # JAX path has no MPI ghost exchange
        return super().forward_common_atomic(
            extended_coord,
            extended_atype,
            jax.lax.stop_gradient(nlist),
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
        )
