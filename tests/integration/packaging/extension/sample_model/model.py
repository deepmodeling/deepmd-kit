# SPDX-License-Identifier: LGPL-3.0-or-later
"""An independently registered model for two site-averaged properties."""

from typing import (
    Self,
)

from dargs import (
    Argument,
)

from deepmd.dpmodel import (
    Component,
    build,
    lookup,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    DPModel,
)


class PairedModel(DPModel):
    """Compose a learned descriptor and a two-channel readout."""

    @classmethod
    def from_config(cls, model_params: dict) -> Self:
        options = model_params.copy()
        average = options.pop("average")
        options["type"] = "standard"
        options["fitting_net"] = {**options["fitting_net"], "intensive": average}
        return cls(atomic_model_=build(options).atomic_model)


def fields() -> list[Argument]:
    standard = lookup("model", "standard").fields()
    return [
        standard.sub_fields["descriptor"],
        standard.sub_fields["fitting_net"],
        Argument("average", bool, optional=True, default=True),
    ]


declaration = Component("model", "paired_model", PairedModel, fields)
