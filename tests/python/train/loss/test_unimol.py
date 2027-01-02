# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol corruption streams and loss declarations."""

import unittest

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.unimol.vocabulary import (
    UNIMOL_ELEMENTS,
)
from deepmd.train.loss.properties.frame import (
    PropertyLoss,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
)
from deepmd.train.loss.unimol.corruption import (
    UniMolFrameTransform,
)
from deepmd.train.loss.unimol.pretraining import (
    UniMolLoss,
)


class TestUniMolFrameTransform(unittest.TestCase):
    def test_supervised_property_keeps_the_original_frame(self) -> None:
        loss = PropertyLoss(task_dim=1, var_name="property")
        self.assertIsNone(loss.frame_transform([*UNIMOL_ELEMENTS, "[MASK]"]))

    def test_invalid_corruption_settings(self) -> None:
        for options, reason in (
            ({"mask_prob": 1.0}, "mask_prob"),
            ({"random_token_prob": 0.6, "leave_unmasked_prob": 0.5}, "sum"),
            ({"noise_type": "invalid"}, "noise_type"),
            (
                {"noise_type": "trunc_normal", "noise": -1.0, "random_token_prob": 0.0},
                "noise",
            ),
            ({"noise": np.nan}, "noise"),
            ({"noise": np.inf}, "noise"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, reason),
            ):
                UniMolLoss(**options).frame_transform([*UNIMOL_ELEMENTS, "[MASK]"])

    def test_an_element_outside_unimol_vocabulary_is_refused(self) -> None:
        """Reject unknown elements before drawing a mask."""
        wider = ["C", "N", "O", "H", "Mg", "[MASK]"]
        transform = UniMolFrameTransform(wider, seed=1)
        frame = {
            "coord": np.array(
                [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.5]]
            ),
            # the third atom is magnesium, which Uni-Mol has no token for
            "atype": np.array([0, 1, 4, 3], dtype=np.int64),
        }
        with self.assertRaisesRegex(ValueError, "cannot express.*Mg.*frame 0"):
            transform(frame, 0)

        ordinary = UniMolFrameTransform(["C", "N", "O", "H", "[MASK]"], seed=1)
        ordinary(
            {
                "coord": frame["coord"],
                "atype": np.array([0, 1, 2, 3], dtype=np.int64),
            },
            0,
        )

    def test_direct_reads_have_independent_reproducible_streams(self) -> None:
        """Unscheduled reads advance only the transform that handles them."""
        type_map = [*UNIMOL_ELEMENTS, "[MASK]"]
        frame = {
            "coord": np.arange(48, dtype=np.float64).reshape(16, 3),
            "atype": np.zeros(16, dtype=np.int64),
        }

        def visits(seed: int, stream: str) -> list[bytes]:
            transform = UniMolFrameTransform(type_map, seed=seed, stream=stream)
            return [
                transform(frame, 0)["unimol_token_target"].tobytes() for _ in range(3)
            ]

        first = visits(1, "training")
        self.assertGreater(len(set(first)), 1)
        self.assertEqual(first, visits(1, "training"))
        self.assertNotEqual(first, visits(2, "training"))
        self.assertNotEqual(first, visits(1, "validation"))

    def test_transform_requires_the_mask_pseudo_element(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\[MASK\]"):
            UniMolFrameTransform(list(UNIMOL_ELEMENTS))


def test_distance_supervision_requires_a_token_column() -> None:
    """Selected sites without distance targets cannot activate the distance head."""
    loss = UniMolLoss(
        masked_token_loss=0,
        masked_coord_loss=0,
        x_norm_loss=0,
        delta_pair_repr_norm_loss=0,
    )
    tokens = torch.ones(2, 1, dtype=torch.int64)
    prediction = torch.zeros(2, 1, 1, requires_grad=True)
    labels = {
        "unimol_token_target": tokens,
        "unimol_dist_target": torch.zeros_like(prediction),
        "unimol_token_mask": torch.zeros_like(tokens),
    }
    for active in (False, True):
        labels["unimol_token_mask"][1] = active
        positions = {}
        report = BatchMetrics(tokens)
        value, _ = loss(
            1.0,
            1,
            {"pair_dist": prediction},
            labels,
            supervised_positions=positions,
            report=report,
        )
        assert report.totals["dist_loss"].weight == int(active)
        assert positions["pair_dist"].tolist() == [[False], [active]]
        assert value.requires_grad is active


def test_invalid_weight_does_not_disable_a_head() -> None:
    for weight in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            UniMolLoss(masked_dist_loss=weight)
