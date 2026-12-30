# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from copy import (
    deepcopy,
)

import numpy as np

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.config.factory import get_model as get_model_dp
from deepmd.dpmodel.model.dp_zbl_model import DPZBLModel as DPZBLModelDP
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.paths import (
    WATER_TABLE,
)
from ...support.model_parity import (
    ModelStatTest,
    ModelTest,
    OutputStatTest,
    _water_inputs,
    attention_energy_config,
)
from ...support.serialization import (
    INSTALLED_TORCH,
    parameterized_cases,
)

if INSTALLED_TORCH:
    from deepmd.execution.bindings.models import DPZBLModel as DPZBLModelTorch
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )
else:
    DPZBLModelTorch = None


def _zbl_config() -> dict:
    return {
        "type_map": ["O", "H", "B"],
        "use_srtab": WATER_TABLE,
        "smin_alpha": 0.1,
        "sw_rmin": 0.2,
        "sw_rmax": 4.0,
        **attention_energy_config(seed=1),
    }


@parameterized_cases(([], [1]), ([[0, 1]], []))
class TestEner(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        pairs, atoms = self.param
        return {
            **_zbl_config(),
            "pair_exclude_types": pairs,
            "atom_exclude_types": atoms,
        }

    dp_class = DPZBLModelDP
    torch_class = DPZBLModelTorch
    args = model_args()


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestZBLEnerModelAPIs(OutputStatTest, unittest.TestCase):
    """Check metadata and atomic outputs for a combined energy and ZBL model."""

    def setUp(self) -> None:
        data = model_args().normalize_value(_zbl_config(), trim_pattern="_*")
        self.config = deepcopy(data)
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.torch_model = DPZBLModelTorch.deserialize(serialized)

        self.coords, self.atype, self.box = _water_inputs()


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestZBLComputeOrLoadStat(ModelStatTest, unittest.TestCase):
    """Check statistics for a tabulated blend with a missing element."""

    def setUp(self) -> None:
        config = _zbl_config()
        config.update(pair_exclude_types=[[0, 1]], atom_exclude_types=[1])
        data = model_args().normalize_value(config, trim_pattern="_*")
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
