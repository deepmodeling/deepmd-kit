# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind portable readouts to trainable networks and task-local state."""

from deepmd.dpmodel import fitting as dp
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.layers.unimol import (
    DistanceHead,
    MaskLMHead,
    NonLinearHead,
)

from .dpa4_ener import (
    SeZMEnergyFittingNet,
)
from .ener_fitting import (
    EnergyFittingNet,
)
from .invar_fitting import (
    FittingModule,
    InvarFitting,
    InvariantFittingModule,
)


class BaseFitting(dp.BaseFitting, registry=dp.BaseFitting):
    """Construct a trainable readout from a portable fitting definition."""


class DensityFittingNet(InvariantFittingModule, dp.DensityFittingNet):
    """Fit scalar electron density at query points."""


class LatentChargeFitting(InvariantFittingModule, dp.LatentChargeFitting):
    """Predict latent charges for long-range interactions."""


class PopulationFitting(InvariantFittingModule, dp.PopulationFitting):
    """Predict alpha and beta populations."""


class PropertyFittingNet(InvariantFittingModule, dp.PropertyFittingNet):
    """Read scalar or vector properties from invariant features."""


class DOSFittingNet(FittingModule, dp.DOSFittingNet):
    """Predict the density of states on a fixed energy grid."""


class DipoleFitting(FittingModule, dp.DipoleFitting):
    """Project dipoles onto the descriptor basis."""


class PolarFitting(FittingModule, dp.PolarFitting):
    """Project polarizabilities onto the descriptor basis."""


class UniMolPretrainFitting(Module, dp.UniMolPretrainFitting):
    """PyTorch pretraining heads for Uni-Mol."""

    _lm_head_cls = MaskLMHead
    _coord_head_cls = NonLinearHead
    _distance_head_cls = DistanceHead


BaseFitting._implementations = {
    dp.DOSFittingNet: DOSFittingNet,
    dp.DensityFittingNet: DensityFittingNet,
    dp.DipoleFitting: DipoleFitting,
    dp.EnergyFittingNet: EnergyFittingNet,
    dp.InvarFitting: InvarFitting,
    dp.PolarFitting: PolarFitting,
    dp.PopulationFitting: PopulationFitting,
    dp.PropertyFittingNet: PropertyFittingNet,
    dp.SeZMEnergyFittingNet: SeZMEnergyFittingNet,
    dp.UniMolPretrainFitting: UniMolPretrainFitting,
}
