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
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils.argcheck import (
    model_args,
)

from ..common import (
    INSTALLED_PT_EXPT,
    parameterized_cases,
)
from .common import (
    ModelStatTest,
    ModelTest,
    OutputStatTest,
    _water_inputs,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.common import (
        to_torch_array,
    )
    from deepmd.pt_expt.model import DPZBLModel as DPZBLModelPTExpt
else:
    DPZBLModelPTExpt = None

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
    pt_expt_class = DPZBLModelPTExpt
    args = model_args()


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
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
        self.pt_expt_model = DPZBLModelPTExpt.deserialize(serialized)

        self.coords, self.atype, self.box = _water_inputs()

        # Build extended coords + nlist for lower-level calls
        rcut = self.dp_model.get_rcut()
        sel = self.dp_model.get_sel()
        nframes, nloc = self.atype.shape[:2]
        coord_normalized = normalize_coord(
            self.coords.reshape(nframes, nloc, 3),
            self.box.reshape(nframes, 3, 3),
        )
        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coord_normalized, self.atype, self.box, rcut
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            nloc,
            rcut,
            sel,
            distinguish_types=False,
        )
        self.extended_coord = extended_coord.reshape(nframes, -1, 3)
        self.extended_atype = extended_atype
        self.mapping = mapping
        self.nlist = nlist

    def test_model_metadata(self) -> None:
        self.assertEqual(self.dp_model.get_rcut(), self.pt_expt_model.get_rcut())
        self.assertEqual(
            self.dp_model.get_type_map(), self.pt_expt_model.get_type_map()
        )
        self.assertEqual(self.dp_model.get_type_map(), ["O", "H", "B"])
        self.assertEqual(self.dp_model.get_sel(), self.pt_expt_model.get_sel())
        self.assertEqual(self.dp_model.get_nsel(), self.pt_expt_model.get_nsel())
        self.assertEqual(self.dp_model.get_nnei(), self.pt_expt_model.get_nnei())
        self.assertEqual(self.dp_model.mixed_types(), self.pt_expt_model.mixed_types())
        # DPZBLModel (LinearEnergyAtomicModel) always uses mixed types
        self.assertTrue(self.dp_model.mixed_types())
        self.assertEqual(
            self.dp_model.has_message_passing(),
            self.pt_expt_model.has_message_passing(),
        )
        self.assertFalse(self.dp_model.has_message_passing())
        self.assertEqual(
            self.dp_model.need_sorted_nlist_for_lower(),
            self.pt_expt_model.need_sorted_nlist_for_lower(),
        )
        self.assertEqual(
            self.dp_model.get_dim_fparam(), self.pt_expt_model.get_dim_fparam()
        )
        self.assertEqual(self.dp_model.get_dim_fparam(), 0)
        self.assertEqual(
            self.dp_model.get_dim_aparam(), self.pt_expt_model.get_dim_aparam()
        )
        self.assertEqual(self.dp_model.get_dim_aparam(), 0)
        self.assertEqual(
            self.dp_model.get_sel_type(), self.pt_expt_model.get_sel_type()
        )
        self.assertEqual(
            self.dp_model.is_aparam_nall(), self.pt_expt_model.is_aparam_nall()
        )
        self.assertFalse(self.dp_model.is_aparam_nall())
        self.assertEqual(self.dp_model.get_ntypes(), self.pt_expt_model.get_ntypes())
        self.assertEqual(self.dp_model.get_ntypes(), 3)

    def test_output_bias(self) -> None:
        dp_bias = to_numpy_array(self.dp_model.get_out_bias())
        pt_bias = to_numpy_array(self.pt_expt_model.get_out_bias())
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
        self.pt_expt_model.set_out_bias(to_torch_array(new_bias))
        np.testing.assert_allclose(
            to_numpy_array(self.pt_expt_model.get_out_bias()),
            new_bias,
            rtol=1e-10,
            atol=1e-10,
        )

    def test_atomic_output_def(self) -> None:
        """Atomic output definitions agree on names and shapes."""
        dp_def = self.dp_model.atomic_output_def()
        pt_def = self.pt_expt_model.atomic_output_def()
        self.assertEqual(set(dp_def.keys()), set(pt_def.keys()))
        for key in dp_def.keys():
            self.assertEqual(dp_def[key].shape, pt_def[key].shape)

    def test_format_nlist(self) -> None:
        """format_nlist should produce the same result in NumPy and PyTorch."""
        dp_nlist = self.dp_model.format_nlist(
            self.extended_coord,
            self.extended_atype,
            self.nlist,
        )
        pt_nlist = to_numpy_array(
            self.pt_expt_model.format_nlist(
                to_torch_array(self.extended_coord),
                to_torch_array(self.extended_atype),
                to_torch_array(self.nlist),
            )
        )
        np.testing.assert_equal(dp_nlist, pt_nlist)

    def test_forward_common_atomic(self) -> None:
        """Compare atomic outputs on the same extended coordinates and neighbors."""
        dp_ret = self.dp_model.atomic_model.forward_common_atomic(
            self.extended_coord,
            self.extended_atype,
            self.nlist,
            mapping=self.mapping,
        )
        pt_ret = self.pt_expt_model.atomic_model.forward_common_atomic(
            to_torch_array(self.extended_coord),
            to_torch_array(self.extended_atype),
            to_torch_array(self.nlist),
            mapping=to_torch_array(self.mapping),
        )
        # Compare the common keys
        common_keys = set(dp_ret.keys()) & set(pt_ret.keys())
        self.assertTrue(len(common_keys) > 0)
        for key in common_keys:
            if dp_ret[key] is not None and pt_ret[key] is not None:
                np.testing.assert_allclose(
                    dp_ret[key],
                    to_numpy_array(pt_ret[key]),
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"Mismatch in forward_common_atomic key '{key}'",
                )

    def test_update_sel(self) -> None:
        """Automatic selection must use the same measured neighbor counts."""
        from unittest.mock import (
            patch,
        )

        from deepmd.dpmodel.model.base_model import (
            BaseModel,
        )
        from deepmd.pt_expt.model import BaseModel as BaseModelPTExpt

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
            "deepmd.pt_expt.neighbor.selection.UpdateSel.get_nbor_stat",
            return_value=(mock_min_nbor_dist, mock_sel),
        ):
            pt_result, pt_min_dist = BaseModelPTExpt.update_sel(
                None, type_map, local_jdata
            )

        self.assertEqual(dp_result, pt_result)
        self.assertEqual(dp_min_dist, pt_min_dist)
        self.assertEqual(dp_result["descriptor"]["sel"], 36)


@parameterized_cases(*ZBL_MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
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

        self._build_models(data, DPZBLModelPTExpt)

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

        # dp / pt_expt sample (numpy)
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

    def _eval_pt_expt(self) -> dict:
        coord_t = to_torch_array(self.coords)
        coord_t.requires_grad_(True)
        return {
            k: v.detach().cpu().numpy()
            for k, v in self.pt_expt_model(
                coord_t,
                to_torch_array(self.atype),
                box=to_torch_array(self.box),
                do_atomic_virial=True,
            ).items()
        }

    def test_compute_stat(self) -> None:
        self._check_statistics(self.np_sample, self.np_sample)
