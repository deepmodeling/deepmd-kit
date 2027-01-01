# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch state and graph execution for atomic energy and property models."""

from collections.abc import (
    Callable,
)

import numpy as np
import torch

from deepmd.dpmodel import atomic_model as dp
from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotential as InnerPotentialDP,
)
from deepmd.execution.descriptors import (
    BaseDescriptor,
)
from deepmd.execution.heads import (
    BaseFitting,
)
from deepmd.execution.interactions import (
    BaseLongRange,
)
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.neighbor.exclusions import (
    AtomExclusions,
    PairExclusions,
)
from deepmd.execution.runtime.precision import (
    descriptor_amp_context,
)
from deepmd.execution.vacuum import (
    can_fold_vacuum_in_fp64,
    static_vacuum_bias,
)


class BaseAtomicModel(Module, dp.BaseAtomicModel, registry=dp.BaseAtomicModel):
    """Evaluate masked and calibrated atomic predictions on a neighbor graph."""

    calibration_buffers = ("out_bias", "out_std")
    _atom_exclusions_cls = AtomExclusions
    _pair_exclusions_cls = PairExclusions
    forward = dp.BaseAtomicModel.forward_common_atomic_graph

    def _get_forward_wrapper_func(
        self, *, atomic_forward: Callable | None = None
    ) -> Callable[..., dict[str, np.ndarray]]:
        """Evaluate calibration samples without gradients in bounded batches."""
        from deepmd.execution.runtime.batch_size import (
            batch_stat_forward,
        )

        forward = super()._get_forward_wrapper_func(atomic_forward=atomic_forward)
        return batch_stat_forward(forward, self.out_bias.device)


class DPAtomicModel(BaseAtomicModel, dp.DPAtomicModel):
    """Bind learned features, the fitting network and optional long-range energy."""

    base_descriptor_cls = BaseDescriptor
    base_fitting_cls = BaseFitting
    base_long_range_cls = BaseLongRange
    _descriptor_amp_context = staticmethod(descriptor_amp_context)

    @torch.no_grad()
    def fold_vacuum_reference(self) -> None:
        """Fold uniform low-precision references in FP64 before deployment."""
        if can_fold_vacuum_in_fp64(self):
            self.fitting_net.bias_atom_e = static_vacuum_bias(self)
            self.fitting_net.vacuum_ref = False
        else:
            super().fold_vacuum_reference()


class DPUniMolAtomicModel(DPAtomicModel, dp.DPUniMolAtomicModel):
    """Read pretraining heads from the complete token sequence."""


class PairTabAtomicModel(BaseAtomicModel, dp.PairTabAtomicModel):
    """Interpolate a fixed table of pair energies."""


class InnerPotential(Module, InnerPotentialDP):
    """Bind the analytical potential's pair tables as device buffers."""


class InnerPotentialAtomicModel(BaseAtomicModel, dp.InnerPotentialAtomicModel):
    """Evaluate an analytical screened pair interaction."""

    _potential_cls = InnerPotential


class LinearEnergyAtomicModel(BaseAtomicModel, dp.LinearEnergyAtomicModel):
    """Combine the calibrated atomic energies of registered child modules."""


class DPZBLLinearEnergyAtomicModel(
    LinearEnergyAtomicModel, dp.DPZBLLinearEnergyAtomicModel
):
    """Interpolate between learned and tabulated energies by local distance."""


BaseAtomicModel._implementations = {
    dp.DPAtomicModel: DPAtomicModel,
    dp.DPUniMolAtomicModel: DPUniMolAtomicModel,
    dp.PairTabAtomicModel: PairTabAtomicModel,
    dp.InnerPotentialAtomicModel: InnerPotentialAtomicModel,
    dp.LinearEnergyAtomicModel: LinearEnergyAtomicModel,
    dp.DPZBLLinearEnergyAtomicModel: DPZBLLinearEnergyAtomicModel,
}
