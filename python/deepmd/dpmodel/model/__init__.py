# SPDX-License-Identifier: LGPL-3.0-or-later
"""Array API models evaluating atomic and query outputs on neighbor graphs."""

from deepmd.dpmodel import (
    atomic_model,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
    serialize_from_file,
)

from .base_model import (
    BaseModel,
)
from .density_model import (
    DensityModel,
)
from .dp_linear_model import (
    LinearEnergyModel,
)
from .dp_model import (
    DPModel,
)
from .dp_zbl_model import (
    DPZBLModel,
)
from .ener_model import (
    EnergyModel,
)
from .model_factory import (
    ModelFactory,
)
from .native_spin_model import (
    NativeSpinEnergyModel,
)
from .spin_model import (
    SpinModel,
)
from .unimol_pretrain_model import (
    UniMolPretrainModel,
)

__all__ = [
    "BaseModel",
    "DPModel",
    "DPZBLModel",
    "DensityModel",
    "EnergyModel",
    "LinearEnergyModel",
    "NativeSpinEnergyModel",
    "SpinModel",
    "UniMolPretrainModel",
    "get_model",
]

_FACTORY = ModelFactory(BaseModel, atomic_model)


def get_model(data: dict) -> BaseModel:
    """Construct a reference model or open a portable model by filename."""
    if data.get("type") == "frozen":
        return deserialize_model(serialize_from_file(data["model_file"]))
    return _FACTORY.get_model(data)
