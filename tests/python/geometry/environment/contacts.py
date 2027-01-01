# SPDX-License-Identifier: LGPL-3.0-or-later
"""Contact observations for clamp response and record tests."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.environment.contact_clamp import (
        ContactClamp,
    )


TYPE_MAP = ["O", "H", "Si"]


def _edge(clamp: ContactClamp, center: int, neighbor: int) -> float:
    return float(np.asarray(clamp.edges)[center, neighbor])


def _observe(
    clamp: ContactClamp,
    distance: list[float] | np.ndarray,
    center: list[int] | np.ndarray,
    neighbor: list[int] | np.ndarray,
    frame: list[int] | np.ndarray,
    mask: list[bool] | np.ndarray | None = None,
) -> None:
    distance = np.asarray(distance, dtype=np.float64)
    if mask is None:
        mask = np.ones(distance.shape[0], dtype=bool)
    clamp.observe(
        distance,
        np.asarray(center),
        np.asarray(neighbor),
        np.asarray(mask),
        np.asarray(frame),
    )
