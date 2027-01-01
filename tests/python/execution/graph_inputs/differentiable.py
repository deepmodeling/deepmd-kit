# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable readout, conditions and sample inputs for graph execution."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)


def _fx_identity(graph: torch.fx.GraphModule, **kwargs: Any) -> torch.fx.GraphModule:
    return graph


class _NoGradReadout(InvarFitting):
    """Custom fitting with an intentional no_grad factor."""

    def call_graph(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        values = super().call_graph(*args, **kwargs)
        with torch.no_grad():
            factor = values["energy"] * 0.01
        values["energy"] = values["energy"] * (factor + 1.0)
        return values


def _ser_model(
    *,
    custom: bool = False,
    numb_fparam: int = 1,
    numb_aparam: int = 0,
) -> EnergyModel:
    descriptor = DescrptSeR(
        3.0, 0.5, [4], ntypes=1, neuron=[4, 8], precision="float64", seed=123
    )
    fitting_cls = _NoGradReadout if custom else InvarFitting
    fitting = fitting_cls(
        "energy",
        1,
        descriptor.get_dim_out(),
        1,
        neuron=[4],
        mixed_types=descriptor.mixed_types(),
        precision="float64",
        seed=124,
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
    )
    return EnergyModel(descriptor, fitting, type_map=["H"]).cpu()


def _h3() -> tuple[torch.Tensor, torch.Tensor]:
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.1]]], dtype=torch.float64
    )
    return coord, torch.zeros((1, 3), dtype=torch.int64)
