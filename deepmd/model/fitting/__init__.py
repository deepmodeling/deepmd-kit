# SPDX-License-Identifier: LGPL-3.0-or-later
from importlib import (
    import_module,
)

from deepmd.dpmodel import fitting as dp

_MODULES = {
    dp.BaseFitting: "base_fitting",
    dp.DOSFittingNet: "dos_fitting",
    dp.DensityFittingNet: "density",
    dp.DipoleFitting: "dipole_fitting",
    dp.EnergyFittingNet: "ener_fitting",
    dp.InvarFitting: "invar_fitting",
    dp.LatentChargeFitting: "latent_charge",
    dp.PolarFitting: "polarizability_fitting",
    dp.PopulationFitting: "population",
    dp.PropertyFittingNet: "property_fitting",
    dp.SeZMEnergyFittingNet: "dpa4_ener",
    dp.UniMolPretrainFitting: "unimol_pretrain",
}
__all__ = [definition.__name__ for definition in _MODULES]


def __getattr__(name: str) -> type:
    """Load the PyTorch implementation on first access."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _MODULES[getattr(dp, name)]
    item = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = item
    return item
