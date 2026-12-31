# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind portable readouts to trainable networks and task-local state."""

from typing import (
    Any,
)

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


class DOSFittingNet(InvariantFittingModule, dp.DOSFittingNet):
    """Predict the density of states on a fixed energy grid."""

    def _save_to_state_dict(
        self, destination: dict, prefix: str, keep_vars: bool
    ) -> None:
        """Write both checkpoint names for the same per-type bias."""
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "bias_dos"] = destination[prefix + "bias_atom_e"]

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Load the bias_atom_e values used for prediction in dual-key records."""
        state_dict.pop(prefix + "bias_dos", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class DipoleFitting(FittingModule, dp.DipoleFitting):
    """Project dipoles onto the descriptor basis."""


class PolarFitting(FittingModule, dp.PolarFitting):
    """Project polarizabilities onto the descriptor basis."""

    finetune_constants = (*FittingModule.finetune_constants, "scale")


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
