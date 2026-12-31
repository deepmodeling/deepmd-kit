# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol corruption streams and loss declarations."""

import unittest

import numpy as np

from deepmd.dpmodel.descriptor.unimol import (
    UNIMOL_ELEMENTS,
)
from deepmd.train.loss.property import (
    PropertyLoss,
)
from deepmd.train.loss.unimol import (
    UniMolLoss,
)
from deepmd.train.loss.unimol_transform import (
    UniMolFrameTransform,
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
