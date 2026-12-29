# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from copy import (
    deepcopy,
)
from unittest.mock import (
    Mock,
    patch,
)

from deepmd.tf.entrypoints.train import (
    update_sel,
)
from deepmd.tf.utils.update_sel import (
    UpdateSel,
)


class TestTrain(unittest.TestCase):
    def setUp(self) -> None:
        get_data = patch("deepmd.tf.entrypoints.train.get_data", return_value=None)
        get_data.start()
        self.addCleanup(get_data.stop)

    @patch.object(UpdateSel, "get_nbor_stat")
    def test_update_sel_hybrid(self, sel_mock: Mock) -> None:
        sel_mock.return_value = 1.0, [10, 20]
        jdata = {
            "model": {
                "descriptor": {
                    "type": "hybrid",
                    "list": [
                        {"type": "se_e2_a", "rcut": 6, "sel": "auto"},
                        {"type": "se_e2_a", "rcut": 6, "sel": "auto:1.5"},
                    ],
                }
            },
            "training": {"training_data": {}},
        }
        expected_out = deepcopy(jdata)
        descriptors = expected_out["model"]["descriptor"]["list"]
        descriptors[0]["sel"] = [12, 24]
        descriptors[1]["sel"] = [16, 32]
        self.assertEqual(update_sel(jdata), expected_out)

    @patch.object(UpdateSel, "get_nbor_stat")
    def test_update_sel_atten(self, sel_mock: Mock) -> None:
        sel_mock.return_value = 1.0, [25]
        for sel, expected in (("auto", 28), (30, 30)):
            with self.subTest(sel=sel):
                jdata = {
                    "model": {
                        "descriptor": {"type": "se_atten", "sel": sel, "rcut": 6}
                    },
                    "training": {"training_data": {}},
                }
                expected_out = deepcopy(jdata)
                expected_out["model"]["descriptor"]["sel"] = expected
                self.assertEqual(update_sel(jdata), expected_out)

    def test_skip_sel(self) -> None:
        for model in (
            {"descriptor": {"type": "loc_frame", "rcut": 6}},
            {"type": "frozen"},
            {"type": "linear_ener", "models": [{"type": "frozen"}, {"type": "frozen"}]},
        ):
            with self.subTest(model=model):
                jdata = {"model": model, "training": {"training_data": {}}}
                self.assertEqual(update_sel(deepcopy(jdata)), jdata)

    @patch.object(UpdateSel, "get_min_nbor_dist", return_value=1.0)
    def test_pairwise_dprc(self, get_min_nbor_dist: Mock) -> None:
        jdata = {
            "model": {
                "type": "pairwise_dprc",
                "models": [{"type": "frozen"}, {"type": "frozen"}],
            },
            "training": {"training_data": {}},
        }
        self.assertEqual(update_sel(deepcopy(jdata)), jdata)
        get_min_nbor_dist.assert_called_once_with(None)
