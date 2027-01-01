# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model composition and charge layout for compact graph operators."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Self,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.terms.inner_potential import (
        InnerPotential,
    )
    from deepmd.dpmodel.composition.terms.learned import (
        DPAtomicModel,
    )
    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )
    from deepmd.execution.kernels.readout.fitting import (
        FittingLayout,
    )


def has_portable_long_range(long_range: Any) -> bool:
    """Check the equations of the complete interaction before specializing it."""
    from deepmd.dpmodel.long_range import (
        LatentChargeLongRange,
        LESKernel,
        SOGKernel,
    )
    from deepmd.dpmodel.long_range.charge_net import (
        LatentChargeFitting,
    )

    return (
        type(long_range) is LatentChargeLongRange
        and type(long_range.charge_net) is LatentChargeFitting
        and type(long_range.kernel) in (LESKernel, SOGKernel)
    )


class ModelParts(NamedTuple):
    """A learned backbone and readouts with an optional additive pair potential.

    The atomic model decides whether the composition preserves the node axis,
    type mapping, cutoff and coefficients required for joint evaluation.
    """

    learned: DPAtomicModel
    pair: InnerPotential | None

    @classmethod
    def resolve(cls, atomic: BaseAtomicModel) -> Self | None:
        """Select a single learned term without losing the parent model's masks."""
        parts = atomic.fused_decomposition()
        if parts is None or parts[0] is None:
            return None
        return cls(*parts)


def charge_layout(learned: DPAtomicModel) -> FittingLayout | None:
    """Match the invariant charge projection and the fixed state of a frame kernel."""
    from deepmd.execution.kernels.readout.fitting import (
        FittingLayout,
        fitting_layout,
    )
    from deepmd.execution.kernels.readout.long_range import (
        MAX_CHANNELS,
        MAX_ORDER,
        kernel_eligible,
    )

    module = learned.long_range
    if (
        not has_portable_long_range(module)
        or learned.requires_l1()
        or module.uses_charge_spin()
        or (module.periodic and module.k_grid_mode != "pme")
        or not kernel_eligible(module.kernel)
        or module.charge_net.dim_out > MAX_CHANNELS
        or module.pme_order > MAX_ORDER
    ):
        return None
    layout = fitting_layout(module.charge_net, gated=False)
    return layout if isinstance(layout, FittingLayout) else None
