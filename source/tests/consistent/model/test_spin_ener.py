# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.model.spin_model import SpinModel as SpinModelDP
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
)
from .common import (
    ModelAPITest,
    ModelStatTest,
    ModelTest,
    _torch_sample,
    _water_inputs,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.common import (
        to_torch_array,
    )
    from deepmd.pt_expt.model.spin_ener_model import (
        SpinEnergyModel as SpinEnergyModelPTExpt,
    )
else:
    SpinEnergyModelPTExpt = None


SPIN_DATA = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [20, 20, 20],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [
            3,
            6,
        ],
        "resnet_dt": False,
        "axis_neuron": 2,
        "precision": "float64",
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [
            5,
            5,
        ],
        "resnet_dt": True,
        "precision": "float64",
        "seed": 1,
        "numb_fparam": 2,
        "numb_aparam": 3,
    },
    "spin": {
        "use_spin": [True, False, False],
        "virtual_scale": [0.3140],
    },
}


class TestSpinEner(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        return SPIN_DATA

    dp_class = SpinModelDP
    pt_expt_class = SpinEnergyModelPTExpt
    args = model_args()

    def setUp(self) -> None:
        self.ntypes = 3
        self.coords, _, self.box = _water_inputs()
        self.atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int32)
        self.spin = np.array(
            [
                0.50,
                0.30,
                0.20,
                0.40,
                0.25,
                0.15,
                0.10,
                0.05,
                0.08,
                0.12,
                0.07,
                0.09,
                0.45,
                0.35,
                0.28,
                0.11,
                0.06,
                0.03,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, -1, 3)
        nframes = 1
        nloc = 6
        numb_fparam = 2
        numb_aparam = 3
        rng = np.random.default_rng(42)
        self.fparam = rng.normal(size=(nframes, numb_fparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        self.aparam = rng.normal(size=(nframes, nloc, numb_aparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )

    def eval_dp(self, dp_obj: Any) -> Any:
        return dp_obj(
            self.coords,
            self.atype,
            self.spin,
            box=self.box,
            fparam=self.fparam,
            aparam=self.aparam,
        )

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        coord_tensor = to_torch_array(self.coords)
        coord_tensor.requires_grad_(True)
        return {
            kk: vv.detach().cpu().numpy()
            for kk, vv in pt_expt_obj(
                coord_tensor,
                to_torch_array(self.atype),
                to_torch_array(self.spin),
                box=to_torch_array(self.box),
                fparam=to_torch_array(self.fparam),
                aparam=to_torch_array(self.aparam),
            ).items()
        }

    output_keys = ("energy", "atom_energy", "mask_mag")


class TestSpinEnerLower(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        return SPIN_DATA

    dp_class = SpinModelDP
    pt_expt_class = SpinEnergyModelPTExpt
    args = model_args()

    def setUp(self) -> None:
        self.ntypes = 3
        coords, _, box = _water_inputs()
        atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int32)
        self.spin = np.array(
            [
                0.50,
                0.30,
                0.20,
                0.40,
                0.25,
                0.15,
                0.10,
                0.05,
                0.08,
                0.12,
                0.07,
                0.09,
                0.45,
                0.35,
                0.28,
                0.11,
                0.06,
                0.03,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, -1, 3)

        rcut = 4.0
        nframes, nloc = atype.shape[:2]
        coord_normalized = normalize_coord(
            coords.reshape(nframes, nloc, 3),
            box.reshape(nframes, 3, 3),
        )
        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coord_normalized, atype, box, rcut
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            nloc,
            rcut,
            [20, 20, 20],
            distinguish_types=True,
        )
        extended_coord = extended_coord.reshape(nframes, -1, 3)
        self.nlist = nlist
        self.extended_coord = extended_coord
        self.extended_atype = extended_atype
        self.mapping = mapping

        # Build extended spin from mapping
        self.extended_spin = np.take_along_axis(
            self.spin,
            np.repeat(mapping[:, :, np.newaxis], 3, axis=2),
            axis=1,
        )

        nframes = 1
        nloc = 6
        numb_fparam = 2
        numb_aparam = 3
        rng = np.random.default_rng(42)
        self.fparam = rng.normal(size=(nframes, numb_fparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        self.aparam = rng.normal(size=(nframes, nloc, numb_aparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )

    def eval_dp(self, dp_obj: Any) -> Any:
        return dp_obj.call_lower(
            self.extended_coord,
            self.extended_atype,
            self.extended_spin,
            self.nlist,
            self.mapping,
            fparam=self.fparam,
            aparam=self.aparam,
        )

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        extended_coord_tensor = to_torch_array(self.extended_coord)
        extended_coord_tensor.requires_grad_(True)
        return {
            kk: vv.detach().cpu().numpy()
            for kk, vv in pt_expt_obj.forward_lower(
                extended_coord_tensor,
                to_torch_array(self.extended_atype),
                to_torch_array(self.extended_spin),
                to_torch_array(self.nlist),
                to_torch_array(self.mapping),
                fparam=to_torch_array(self.fparam),
                aparam=to_torch_array(self.aparam),
            ).items()
        }

    output_keys = ("energy", "atom_energy", "extended_mask_mag")


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestSpinEnerComputeOrLoadStat(ModelStatTest, unittest.TestCase):
    """Check saved statistics for spin models with frame and atom parameters."""

    def setUp(self) -> None:
        data = model_args().normalize_value(
            copy.deepcopy(SPIN_DATA),
            trim_pattern="_*",
        )

        self._build_models(data, SpinEnergyModelPTExpt)

        self.coords, _, self.box = _water_inputs()
        self.atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int32)
        self.spin = np.array(
            [
                0.50,
                0.30,
                0.20,
                0.40,
                0.25,
                0.15,
                0.10,
                0.05,
                0.08,
                0.12,
                0.07,
                0.09,
                0.45,
                0.35,
                0.28,
                0.11,
                0.06,
                0.03,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, -1, 3)

        natoms = 6
        nframes = 3
        numb_fparam = 2
        numb_aparam = 3
        rng = np.random.default_rng(42)
        coords_stat = rng.normal(size=(nframes, natoms, 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        atype_stat = np.array([[0, 0, 1, 0, 1, 1]] * nframes, dtype=np.int32)
        box_stat = np.tile(
            np.eye(3, dtype=GLOBAL_NP_FLOAT_PRECISION).reshape(1, 3, 3) * 13.0,
            (nframes, 1, 1),
        )
        # natoms: [total, real, type0_count, type1_count, type2_count]
        natoms_stat = np.array([[natoms, natoms, 3, 3, 0]] * nframes, dtype=np.int32)
        energy_stat = rng.normal(size=(nframes, 1)).astype(GLOBAL_NP_FLOAT_PRECISION)
        spin_stat = rng.normal(size=(nframes, natoms, 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        fparam_stat = rng.normal(size=(nframes, numb_fparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        aparam_stat = rng.normal(size=(nframes, natoms, numb_aparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )

        # dp sample (numpy)
        np_sample = {
            "coord": coords_stat,
            "atype": atype_stat,
            "atype_ext": atype_stat,
            "box": box_stat,
            "natoms": natoms_stat,
            "energy": energy_stat,
            "find_energy": np.float32(1.0),
            "spin": spin_stat,
            "fparam": fparam_stat,
            "find_fparam": np.float32(1.0),
            "aparam": aparam_stat,
            "find_aparam": np.float32(1.0),
        }
        self.np_sample = np_sample
        self.pt_sample = _torch_sample(np_sample)

        # fparam/aparam for eval
        nframes_eval = 1
        nloc_eval = 6
        self.fparam = rng.normal(size=(nframes_eval, numb_fparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        self.aparam = rng.normal(size=(nframes_eval, nloc_eval, numb_aparam)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )

    def _eval_dp(self) -> dict:
        return self.dp_model(
            self.coords,
            self.atype,
            self.spin,
            box=self.box,
            fparam=self.fparam,
            aparam=self.aparam,
        )

    def _eval_pt_expt(self) -> dict:
        coord_t = to_torch_array(self.coords)
        coord_t.requires_grad_(True)
        return {
            k: v.detach().cpu().numpy()
            for k, v in self.pt_expt_model(
                coord_t,
                to_torch_array(self.atype),
                to_torch_array(self.spin),
                box=to_torch_array(self.box),
                fparam=to_torch_array(self.fparam),
                aparam=to_torch_array(self.aparam),
            ).items()
        }

    def test_compute_stat(self) -> None:
        self._check_statistics(self.np_sample, self.pt_sample)


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestSpinEnerModelAPIs(ModelAPITest, unittest.TestCase):
    """Check metadata for a magnetic model restored from NumPy weights."""

    def setUp(self) -> None:
        data = model_args().normalize_value(
            copy.deepcopy(SPIN_DATA),
            trim_pattern="_*",
        )
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.pt_expt_model = SpinEnergyModelPTExpt.deserialize(serialized)

    def test_model_metadata(self) -> None:
        self.assertEqual(self.dp_model.get_rcut(), self.pt_expt_model.get_rcut())
        self.assertAlmostEqual(self.dp_model.get_rcut(), 4.0)
        self.assertEqual(
            self.dp_model.get_type_map(), self.pt_expt_model.get_type_map()
        )
        self.assertEqual(self.dp_model.get_type_map(), ["O", "H", "B"])
        self.assertEqual(self.dp_model.get_ntypes(), self.pt_expt_model.get_ntypes())
        self.assertEqual(self.dp_model.get_ntypes(), 3)
        self.assertEqual(
            self.dp_model.get_sel_type(), self.pt_expt_model.get_sel_type()
        )
        self.assertEqual(
            self.dp_model.get_dim_fparam(), self.pt_expt_model.get_dim_fparam()
        )
        self.assertEqual(self.dp_model.get_dim_fparam(), 2)
        self.assertEqual(
            self.dp_model.get_dim_aparam(), self.pt_expt_model.get_dim_aparam()
        )
        self.assertEqual(self.dp_model.get_dim_aparam(), 3)
        self.assertEqual(self.dp_model.get_nnei(), self.pt_expt_model.get_nnei())
        self.assertEqual(self.dp_model.get_nsel(), self.pt_expt_model.get_nsel())
        self.assertEqual(
            self.dp_model.is_aparam_nall(), self.pt_expt_model.is_aparam_nall()
        )
        self.assertTrue(self.dp_model.has_spin())
        self.assertTrue(self.pt_expt_model.has_spin())
