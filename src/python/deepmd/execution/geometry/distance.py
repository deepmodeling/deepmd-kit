# SPDX-License-Identifier: LGPL-3.0-or-later
"""Closest site distances for descriptor tabulation."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.dpmodel.composition.models.deep_spin import (
    SpinModelBase,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    virtual_site_types,
)
from deepmd.execution.geometry.statistics import (
    NeighborStatOP,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )


def distance_inputs(model: BaseModel) -> FrameRequirements:
    """Select only the columns needed to locate the descriptor's sites."""
    if isinstance(model, SpinModelBase):
        return FrameRequirements(
            conditions={"spin": QuantitySpec(("atom", "xyz"), "μB")}
        )
    return FrameRequirements()


def minimum_distances(model: BaseModel, frames: AtomicFrames) -> np.ndarray:
    """Find the closest pair per padded host frame, including periodic self-images.

    Distances are in Å. An isolated site has no finite neighbor. DeepSpin
    placeholders coincide with their owners and are excluded from every pair
    by the descriptor. Active virtual sites participate at their displaced
    positions, including their distances to their own real sites.
    """
    positions = frames.positions
    types = frames.atom_types
    if isinstance(model, SpinModelBase):
        spin = frames.conditions["spin"]
        if spin is None or (
            spin.frame_present is not None and not spin.frame_present.all()
        ):
            raise ValueError(
                "DeepSpin tabulation requires spin for every selected frame"
            )
        active = (types >= 0) & model.spin.get_use_spin()[types]
        if spin.row_present is not None and np.any(active & ~spin.row_present):
            raise ValueError("Missing spin on a magnetic site for DeepSpin tabulation")
        offsets = model.virtual_displacement(
            spin.values, types, model.spin.get_virtual_scale_mask()
        )
        virtual = virtual_site_types(types, model.ntypes_real)
        types = np.concatenate((types, np.where(active, virtual, -1)), axis=1)
        positions = np.concatenate((positions, positions + offsets), axis=1)
    # The counting radius does not restrict the nearest-image search.
    squared, _ = NeighborStatOP(1, 1e-6, mixed_types=True)(
        positions, types, frames.cell
    )
    return np.sqrt(squared.min(axis=1, initial=np.inf))
