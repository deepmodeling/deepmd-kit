# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training utilities for the TensorFlow 2 eager backend."""

from deepmd.dpmodel.train.data import (
    get_additional_data_requirement,
)

from .trainer import (
    DPTrainer,
    Trainer,
)

__all__ = [
    "DPTrainer",
    "Trainer",
    "get_additional_data_requirement",
]
