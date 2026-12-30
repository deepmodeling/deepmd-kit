# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame conditions and element references for charge and spin."""

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import numpy as np


@dataclass(frozen=True)
class ChargeSpinCondition:
    """Per-node charge and spin condition evaluated from the frame state.

    Attributes
    ----------
    q_signed : Array
        Coordination-gated signed charge share with shape ``(N,)``.
    s_eff : Array
        Coordination-gated unpaired-electron share with shape ``(N,)``.
    features : Array
        Bounded node condition vector with shape ``(N, features)``.
    degree : Array
        Smooth envelope-squared coordination of each atom with shape ``(N,)``.
    state : Array, optional
        Deviation of the atom's frame state from the reference condition of its
        element, with shape ``(N,)``.
    """

    q_signed: Any
    s_eff: Any
    features: Any
    degree: Any
    state: Any | None = None


def default_reference_charge_spin(ntypes: int, dtype: Any) -> np.ndarray:
    """Reference condition ``(0, 1)`` of every type.

    The neutral singlet is the condition the model is referenced to when its
    preset names no per-element state; an atomic model that knows the state
    its preset belongs to replaces this table through
    ``set_reference_charge_spin``.
    """
    reference = np.zeros((ntypes, 2), dtype=dtype)
    reference[:, 1] = 1.0
    return reference
