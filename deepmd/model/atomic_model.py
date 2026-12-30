# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch state and graph execution for atomic energy and property models."""

from collections.abc import (
    Callable,
)

import numpy as np

from deepmd.dpmodel import atomic_model as dp
from deepmd.execution.neighbor.exclude_mask import (
    AtomExcludeMask,
    PairExcludeMask,
)
from deepmd.execution.runtime.precision import (
    descriptor_amp_context,
)
from deepmd.model.descriptor import (
    BaseDescriptor,
)
from deepmd.model.fitting import (
    BaseFitting,
)
from deepmd.model.long_range import (
    BaseLongRange,
)
from deepmd.model.module import (
    Module,
)
from deepmd.model.nn.inner_potential import (
    InnerPotential,
)


class BaseAtomicModel(Module, dp.BaseAtomicModel, registry=dp.BaseAtomicModel):
    """Evaluate masked and calibrated atomic predictions on a neighbor graph."""

    _atom_exclude_mask_cls = AtomExcludeMask
    _pair_exclude_mask_cls = PairExcludeMask
    forward = dp.BaseAtomicModel.forward_common_atomic_graph

    def _get_forward_wrapper_func(
        self, *, atomic_forward: Callable | None = None
    ) -> Callable[..., dict[str, np.ndarray]]:
        """Evaluate calibration samples without gradients in bounded batches."""
        from deepmd.execution.runtime.batch_size import (
            batch_stat_forward,
        )

        forward = super()._get_forward_wrapper_func(atomic_forward=atomic_forward)
        return batch_stat_forward(forward)

    @classmethod
    def _implementation(cls, definition: type) -> type["BaseAtomicModel"] | None:
        """Resolve portable record names and aliases through the shared registry."""
        return _ATOMIC_CLASSES.get(definition)


class DPAtomicModel(BaseAtomicModel, dp.DPAtomicModel):
    """Bind learned features, the fitting network and optional long-range energy."""

    base_descriptor_cls = BaseDescriptor
    base_fitting_cls = BaseFitting
    base_long_range_cls = BaseLongRange
    _descriptor_amp_context = staticmethod(descriptor_amp_context)


class DPUniMolAtomicModel(DPAtomicModel, dp.DPUniMolAtomicModel):
    """Read pretraining heads from the complete token sequence."""


class PairTabAtomicModel(BaseAtomicModel, dp.PairTabAtomicModel):
    """Interpolate a fixed table of pair energies."""


class InnerPotentialAtomicModel(BaseAtomicModel, dp.InnerPotentialAtomicModel):
    """Evaluate an analytical screened pair interaction."""

    _potential_cls = InnerPotential


class LinearEnergyAtomicModel(BaseAtomicModel, dp.LinearEnergyAtomicModel):
    """Combine the calibrated atomic energies of registered child modules."""


class DPZBLLinearEnergyAtomicModel(
    LinearEnergyAtomicModel, dp.DPZBLLinearEnergyAtomicModel
):
    """Interpolate between learned and tabulated energies by local distance."""


_ATOMIC_CLASSES = {
    dp.DPAtomicModel: DPAtomicModel,
    dp.PairTabAtomicModel: PairTabAtomicModel,
    dp.InnerPotentialAtomicModel: InnerPotentialAtomicModel,
    dp.LinearEnergyAtomicModel: LinearEnergyAtomicModel,
    dp.DPZBLLinearEnergyAtomicModel: DPZBLLinearEnergyAtomicModel,
}
