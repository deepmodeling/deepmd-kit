# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.model.dp_zbl_model import DPZBLModel as DPZBLModelDP
from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils.argcheck import (
    model_args,
)

from ..common import (
    INSTALLED_TORCH,
    parameterized_cases,
)
from .common import (
    ModelStatTest,
    ModelTest,
    OutputStatTest,
    _water_inputs,
)

if INSTALLED_TORCH:
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )
    from deepmd.model import DPZBLModel as DPZBLModelTorch
else:
    DPZBLModelTorch = None

TABLE = str(
    Path(__file__).parents[2] / "data/water/zbl_tab_potential/H2O_tab_potential.txt"
)


ZBL_MODEL_EXCLUSION_CURATED_CASES = (
    ([], []),
    ([], [1]),
    ([[0, 1]], []),
    ([[0, 1]], [1]),
)

ZBL_MODEL_STAT_CURATED_CASES = (
    (([], []),),
    (([[0, 1]], [1]),),
)


@parameterized_cases(*ZBL_MODEL_EXCLUSION_CURATED_CASES)
class TestEner(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        return {
            "type_map": ["O", "H", "B"],
            "use_srtab": TABLE,
            "smin_alpha": 0.1,
            "sw_rmin": 0.2,
            "sw_rmax": 4.0,
            "pair_exclude_types": pair_exclude_types,
            "atom_exclude_types": atom_exclude_types,
            "descriptor": {
                "type": "se_atten",
                "sel": 40,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [3, 6],
                "axis_neuron": 2,
                "attn": 8,
                "attn_layer": 2,
                "attn_dotr": True,
                "attn_mask": False,
                "activation_function": "tanh",
                "scaling_factor": 1.0,
                "normalize": False,
                "temperature": 1.0,
                "set_davg_zero": True,
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [5, 5],
                "resnet_dt": True,
                "seed": 1,
            },
        }

    dp_class = DPZBLModelDP
    torch_class = DPZBLModelTorch
    args = model_args()


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestZBLEnerModelAPIs(OutputStatTest, unittest.TestCase):
    """Check metadata and atomic outputs for a combined energy and ZBL model."""

    def setUp(self) -> None:
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H", "B"],
                "use_srtab": TABLE,
                "smin_alpha": 0.1,
                "sw_rmin": 0.2,
                "sw_rmax": 4.0,
                "descriptor": {
                    "type": "se_atten",
                    "sel": 40,
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "neuron": [3, 6],
                    "axis_neuron": 2,
                    "attn": 8,
                    "attn_layer": 2,
                    "attn_dotr": True,
                    "attn_mask": False,
                    "activation_function": "tanh",
                    "scaling_factor": 1.0,
                    "normalize": False,
                    "temperature": 1.0,
                    "set_davg_zero": True,
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [5, 5],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                },
            },
            trim_pattern="_*",
        )
        self.config = deepcopy(data)
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.torch_model = DPZBLModelTorch.deserialize(serialized)

        self.coords, self.atype, self.box = _water_inputs()

    def test_model_metadata(self) -> None:
        self.assertEqual(self.dp_model.get_rcut(), self.torch_model.get_rcut())
        self.assertEqual(self.dp_model.get_type_map(), self.torch_model.get_type_map())
        self.assertEqual(self.dp_model.get_type_map(), ["O", "H", "B"])
        self.assertEqual(self.dp_model.get_sel(), self.torch_model.get_sel())
        self.assertEqual(self.dp_model.get_nsel(), self.torch_model.get_nsel())
        self.assertEqual(self.dp_model.get_nnei(), self.torch_model.get_nnei())
        self.assertEqual(self.dp_model.mixed_types(), self.torch_model.mixed_types())
        # DPZBLModel (LinearEnergyAtomicModel) always uses mixed types
        self.assertTrue(self.dp_model.mixed_types())
        self.assertEqual(
            self.dp_model.has_message_passing(),
            self.torch_model.has_message_passing(),
        )
        self.assertFalse(self.dp_model.has_message_passing())
        self.assertEqual(
            self.dp_model.need_sorted_nlist_for_lower(),
            self.torch_model.need_sorted_nlist_for_lower(),
        )
        self.assertEqual(
            self.dp_model.get_dim_fparam(), self.torch_model.get_dim_fparam()
        )
        self.assertEqual(self.dp_model.get_dim_fparam(), 0)
        self.assertEqual(
            self.dp_model.get_dim_aparam(), self.torch_model.get_dim_aparam()
        )
        self.assertEqual(self.dp_model.get_dim_aparam(), 0)
        self.assertEqual(self.dp_model.get_sel_type(), self.torch_model.get_sel_type())
        self.assertEqual(
            self.dp_model.is_aparam_nall(), self.torch_model.is_aparam_nall()
        )
        self.assertFalse(self.dp_model.is_aparam_nall())
        self.assertEqual(self.dp_model.get_ntypes(), self.torch_model.get_ntypes())
        self.assertEqual(self.dp_model.get_ntypes(), 3)

    def test_output_bias(self) -> None:
        dp_bias = to_numpy_array(self.dp_model.get_out_bias())
        pt_bias = to_numpy_array(self.torch_model.get_out_bias())
        np.testing.assert_allclose(dp_bias, pt_bias, rtol=1e-10, atol=1e-10)
        # Verify shape: ntypes=3 for ZBL model
        self.assertEqual(dp_bias.shape[1], 3)
        self.assertGreater(dp_bias.shape[0], 0)

        new_bias = dp_bias + 1.0
        self.dp_model.set_out_bias(new_bias)
        np.testing.assert_allclose(
            to_numpy_array(self.dp_model.get_out_bias()),
            new_bias,
            rtol=1e-10,
            atol=1e-10,
        )
        self.torch_model.set_out_bias(to_torch_tensor(new_bias))
        np.testing.assert_allclose(
            to_numpy_array(self.torch_model.get_out_bias()),
            new_bias,
            rtol=1e-10,
            atol=1e-10,
        )

    def test_update_sel(self) -> None:
        """Automatic selection must use the same measured neighbor counts."""
        from unittest.mock import (
            patch,
        )

        from deepmd.dpmodel.model.base_model import (
            BaseModel,
        )
        from deepmd.model import BaseModel as BaseModelTorch

        mock_min_nbor_dist = 0.5
        mock_sel = [30]
        local_jdata = {
            "type_map": ["O", "H", "B"],
            "use_srtab": TABLE,
            "smin_alpha": 0.1,
            "sw_rmin": 0.2,
            "sw_rmax": 4.0,
            "descriptor": {
                "type": "se_atten",
                "sel": "auto",
                "rcut_smth": 0.5,
                "rcut": 4.0,
            },
            "fitting_net": {
                "neuron": [5, 5],
            },
        }
        type_map = ["O", "H", "B"]

        with patch(
            "deepmd.dpmodel.neighbor.update_sel.UpdateSel.get_nbor_stat",
            return_value=(mock_min_nbor_dist, mock_sel),
        ):
            dp_result, dp_min_dist = BaseModel.update_sel(None, type_map, local_jdata)

        with patch(
            "deepmd.execution.neighbor.selection.UpdateSel.get_nbor_stat",
            return_value=(mock_min_nbor_dist, mock_sel),
        ):
            pt_result, pt_min_dist = BaseModelTorch.update_sel(
                None, type_map, local_jdata
            )

        self.assertEqual(dp_result, pt_result)
        self.assertEqual(dp_min_dist, pt_min_dist)
        self.assertEqual(dp_result["descriptor"]["sel"], 36)


@parameterized_cases(*ZBL_MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestZBLComputeOrLoadStat(ModelStatTest, unittest.TestCase):
    """Check descriptor statistics and output bias for a combined ZBL model."""

    def setUp(self) -> None:
        ((pair_exclude_types, atom_exclude_types),) = self.param
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H", "B"],
                "use_srtab": TABLE,
                "smin_alpha": 0.1,
                "sw_rmin": 0.2,
                "sw_rmax": 4.0,
                "pair_exclude_types": pair_exclude_types,
                "atom_exclude_types": atom_exclude_types,
                "descriptor": {
                    "type": "se_atten",
                    "sel": 40,
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "neuron": [3, 6],
                    "axis_neuron": 2,
                    "attn": 8,
                    "attn_layer": 2,
                    "attn_dotr": True,
                    "attn_mask": False,
                    "activation_function": "tanh",
                    "scaling_factor": 1.0,
                    "normalize": False,
                    "temperature": 1.0,
                    "set_davg_zero": True,
                    "type_one_side": True,
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [5, 5],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                },
            },
            trim_pattern="_*",
        )

        self._build_models(data, DPZBLModelTorch)

        self.coords, self.atype, self.box = _water_inputs()

        natoms = 6
        nframes = 3
        rng = np.random.default_rng(42)
        coords_stat = rng.normal(size=(nframes, natoms, 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        atype_stat = np.array([[0, 0, 1, 1, 1, 1]] * nframes, dtype=np.int32)
        box_stat = np.tile(
            np.eye(3, dtype=GLOBAL_NP_FLOAT_PRECISION).reshape(1, 3, 3) * 13.0,
            (nframes, 1, 1),
        )
        natoms_stat = np.array(
            [[natoms, natoms, 2, 4, 0]] * nframes, dtype=np.int32
        )  # 3 types: O=2, H=4, B=0
        energy_stat = rng.normal(size=(nframes, 1)).astype(GLOBAL_NP_FLOAT_PRECISION)

        # dp / torch sample (numpy)
        np_sample = {
            "coord": coords_stat,
            "atype": atype_stat,
            "atype_ext": atype_stat,
            "box": box_stat,
            "natoms": natoms_stat,
            "energy": energy_stat,
            "find_energy": np.float32(1.0),
        }
        self.np_sample = np_sample

    def _eval_dp(self) -> dict:
        return self.dp_model(self.coords, self.atype, box=self.box)

    def _eval_torch(self) -> dict:
        coord_t = to_torch_tensor(self.coords)
        coord_t.requires_grad_(True)
        return {
            k: v.detach().cpu().numpy()
            for k, v in self.torch_model(
                coord_t,
                to_torch_tensor(self.atype),
                box=to_torch_tensor(self.box),
                do_atomic_virial=True,
            ).items()
        }

    def test_compute_stat(self) -> None:
        self._check_statistics(self.np_sample, self.np_sample)
