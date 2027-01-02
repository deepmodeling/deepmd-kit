# SPDX-License-Identifier: LGPL-3.0-or-later
"""An affine readout for pairs of extensive properties."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.dpmodel import (
    Component,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)


class PairedReadout(PropertyFittingNet):
    def __init__(self, label: str, **kwargs: Any) -> None:
        super().__init__(property_name=label, task_dim=2, neuron=[], seed=11, **kwargs)


def fields() -> list[Argument]:
    return [Argument("label", str, optional=True, default="responses")]


declaration = Component(
    "fitting", "paired", PairedReadout, fields, aliases=("external_alias",)
)
