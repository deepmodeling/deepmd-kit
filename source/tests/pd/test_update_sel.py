# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from unittest.mock import (
    MagicMock,
    patch,
)

from deepmd.pd.model.model.model import (
    BaseModel,
)
from deepmd.pd.utils.update_sel import (
    UpdateSel,
)


class TestUpdateSel(unittest.TestCase):
    @patch.object(UpdateSel, "get_nbor_stat")
    def test_descriptor_sel(self, nbor_stat: MagicMock) -> None:
        for name, counts, sel, expected in (
            ("se_e2_a", [10, 20], "auto", [12, 24]),
            ("se_atten", [25], "auto", 28),
            ("se_atten", [25], 30, 30),
        ):
            with self.subTest(descriptor=name, sel=sel):
                nbor_stat.return_value = 0.5, counts
                descriptor = {"type": name, "rcut": 6, "sel": sel}
                model, distance = BaseModel.update_sel(
                    None, None, {"descriptor": descriptor}
                )
                self.assertEqual(model, {"descriptor": {**descriptor, "sel": expected}})
                self.assertEqual(distance, 0.5)

    @patch.object(UpdateSel, "get_nbor_stat")
    def test_update_sel_dpa2_auto(self, nbor_stat: MagicMock) -> None:
        nbor_stat.return_value = 0.5, [25]
        descriptor = {
            "type": "dpa2",
            "repinit": {
                "rcut": 6.0,
                "nsel": "auto",
                "three_body_rcut": 4.0,
                "three_body_sel": "auto",
            },
            "repformer": {"rcut": 4.0, "nsel": "auto"},
        }
        model, distance = BaseModel.update_sel(None, None, {"descriptor": descriptor})
        self.assertEqual(distance, 0.5)
        self.assertEqual(
            model["descriptor"],
            {
                "type": "dpa2",
                "repinit": {
                    "rcut": 6.0,
                    "nsel": 28,
                    "three_body_rcut": 4.0,
                    "three_body_sel": 28,
                },
                "repformer": {"rcut": 4.0, "nsel": 28},
            },
        )

    def test_skip_frozen(self) -> None:
        model, distance = BaseModel.update_sel(None, None, {"type": "frozen"})
        self.assertEqual(model, {"type": "frozen"})
        self.assertIsNone(distance)
