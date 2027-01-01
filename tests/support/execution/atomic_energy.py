# SPDX-License-Identifier: LGPL-3.0-or-later

import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)


def atomic_energy_reference(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    *,
    fparam: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the atomic equations on explicit slots and sum by frame."""
    atomic = model.atomic_model
    positions, types, mapping, slots = extend_input_and_build_neighbor_list(
        coord,
        atype,
        model.get_rcut(),
        model.get_sel(),
        mixed_types=model.mixed_types(),
        box=box,
        pair_excl=atomic.pair_excl,
    )
    result = atomic.forward_common_atomic(
        positions, types, slots, mapping=mapping, fparam=fparam
    )
    return {**result, "energy_redu": result["energy"].sum(dim=1)}
