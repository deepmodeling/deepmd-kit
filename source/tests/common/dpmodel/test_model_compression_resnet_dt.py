# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.dpmodel.entrypoints.compress import (
    enable_compression,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.dpmodel.utils.serialization import (
    load_dp_model,
    save_dp_model,
)
from deepmd.utils.tabulate_math import (
    DPTabulate,
)


class TestDPModelCompressionResnetDt(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = np.array(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.2, 0.1, 0.0],
                    [0.1, 1.4, 0.0],
                    [1.5, 1.5, 0.1],
                ]
            ],
            dtype=np.float64,
        )
        self.atype = np.array([[0, 0, 1, 1]], dtype=np.int32)
        self.nlist = np.array([[[1, 2], [0, 2], [0, 3], [0, 2]]], dtype=np.int64)

    def test_se_e2_a_resnet_dt_compression(self) -> None:
        for neuron in ([1, 2, 4], [2, 4, 8], [8, 16, 32], [8, 8, 8]):
            for type_one_side, exclude_types in (
                (True, []),
                (False, []),
                (False, [[0, 1]]),
            ):
                with self.subTest(
                    neuron=neuron,
                    type_one_side=type_one_side,
                    exclude_types=exclude_types,
                ):
                    descriptor = DescrptSeA(
                        rcut=4.0,
                        rcut_smth=3.5,
                        sel=[1, 1],
                        neuron=neuron,
                        axis_neuron=2,
                        resnet_dt=True,
                        type_one_side=type_one_side,
                        exclude_types=exclude_types,
                        precision="float64",
                        seed=1234,
                    )
                    expected = descriptor.call(self.coord, self.atype, self.nlist)

                    compressed = DescrptSeA.deserialize(descriptor.serialize())
                    compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
                    actual = compressed.call(self.coord, self.atype, self.nlist)
                    reloaded = DescrptSeA.deserialize(
                        copy.deepcopy(compressed.serialize())
                    )
                    reloaded_out = reloaded.call(self.coord, self.atype, self.nlist)

                    for exp_i, act_i, rel_i in zip(
                        expected, actual, reloaded_out, strict=True
                    ):
                        if exp_i is None:
                            self.assertIsNone(act_i)
                            self.assertIsNone(rel_i)
                        else:
                            np.testing.assert_allclose(
                                act_i, exp_i, rtol=0.0, atol=1e-10
                            )
                            np.testing.assert_allclose(
                                rel_i, exp_i, rtol=0.0, atol=1e-10
                            )

    def test_se_r_resnet_dt_compression(self) -> None:
        for neuron in ([1, 2, 4], [8, 16, 32]):
            with self.subTest(neuron=neuron):
                descriptor = DescrptSeR(
                    rcut=4.0,
                    rcut_smth=3.5,
                    sel=[1, 1],
                    neuron=neuron,
                    resnet_dt=True,
                    precision="float64",
                    seed=1234,
                )
                expected = descriptor.call(self.coord, self.atype, self.nlist)

                compressed = DescrptSeR.deserialize(descriptor.serialize())
                compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
                actual = compressed.call(self.coord, self.atype, self.nlist)

                for exp_i, act_i in zip(expected, actual, strict=True):
                    if exp_i is None:
                        self.assertIsNone(act_i)
                    else:
                        np.testing.assert_allclose(act_i, exp_i, rtol=0.0, atol=1e-10)

    def test_dpa1_resnet_dt_compression(self) -> None:
        for attn_layer in (0, 1):
            for type_one_side in (False, True):
                with self.subTest(attn_layer=attn_layer, type_one_side=type_one_side):
                    descriptor = DescrptDPA1(
                        rcut=4.0,
                        rcut_smth=3.5,
                        sel=2,
                        ntypes=2,
                        neuron=[4, 8, 16],
                        axis_neuron=2,
                        tebd_dim=4,
                        tebd_input_mode="strip",
                        resnet_dt=True,
                        type_one_side=type_one_side,
                        attn_layer=attn_layer,
                        precision="float64",
                        seed=1234,
                    )
                    expected = descriptor.call(self.coord, self.atype, self.nlist)

                    compressed = DescrptDPA1.deserialize(descriptor.serialize())
                    compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
                    actual = compressed.call(self.coord, self.atype, self.nlist)

                    for exp_i, act_i in zip(expected, actual, strict=True):
                        if exp_i is None:
                            self.assertIsNone(act_i)
                        else:
                            np.testing.assert_allclose(
                                act_i, exp_i, rtol=0.0, atol=1e-10
                            )

    def test_se_e3_and_se_e3_tebd_resnet_dt_tabulate_derivatives(self) -> None:
        se_t = DescrptSeT(
            rcut=4.0,
            rcut_smth=3.5,
            sel=[1, 1],
            neuron=[4, 8, 16],
            resnet_dt=True,
            precision="float64",
            seed=1234,
        )
        se_t_tebd = DescrptSeTTebd(
            rcut=4.0,
            rcut_smth=3.5,
            sel=2,
            ntypes=2,
            neuron=[4, 8, 16],
            tebd_dim=4,
            tebd_input_mode="strip",
            resnet_dt=True,
            precision="float64",
            seed=1234,
        )
        xx = np.array([-1.2, -0.35, 0.0, 0.45, 1.3], dtype=np.float64)
        eps1 = 1e-6
        eps2 = 1e-4
        for descrpt, net_mod in (
            (se_t, se_t.embeddings[(0, 0)]),
            (se_t_tebd, se_t_tebd.se_ttebd.embeddings[0]),
        ):
            tab = DPTabulate(
                descrpt,
                [4, 8, 16],
                type_one_side=False,
                exclude_types=[],
                activation_fn="tanh",
            )
            vv, dd, d2 = tab._make_data(xx, 0)
            f0 = net_mod.call(xx[:, None])
            fp1 = net_mod.call((xx + eps1)[:, None])
            fm1 = net_mod.call((xx - eps1)[:, None])
            fp2 = net_mod.call((xx + eps2)[:, None])
            fm2 = net_mod.call((xx - eps2)[:, None])
            np.testing.assert_allclose(vv, f0, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(
                dd, (fp1 - fm1) / (2.0 * eps1), rtol=1e-7, atol=1e-9
            )
            np.testing.assert_allclose(
                d2, (fp2 - 2.0 * f0 + fm2) / (eps2 * eps2), rtol=1e-6, atol=1e-7
            )

    def test_dpmodel_compress_entrypoint_with_descriptor_resnet_dt(self) -> None:
        model_data = {
            "type": "standard",
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "rcut": 4.0,
                "rcut_smth": 3.5,
                "sel": [1, 1],
                "neuron": [8, 16, 32],
                "axis_neuron": 4,
                "resnet_dt": True,
                "type_one_side": True,
                "precision": "float64",
                "seed": 1234,
            },
            "fitting_net": {
                "type": "ener",
                "neuron": [16, 16],
                "resnet_dt": True,
                "precision": "float64",
                "seed": 5678,
            },
        }
        model = get_model(model_data)
        model.min_nbor_dist = 1.0
        expected_output = model.call(self.coord, self.atype)

        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "model.dp"
            output_file = Path(tmpdir) / "model-compressed.dp"
            save_dp_model(
                str(input_file),
                {
                    "model": model.serialize(),
                    "model_def_script": model_data,
                    "min_nbor_dist": 1.0,
                },
            )
            enable_compression(
                str(input_file),
                str(output_file),
                stride=0.001,
                extrapolate=5,
                check_frequency=-1,
            )
            compressed = load_dp_model(str(output_file))
            reloaded = BaseModel.deserialize(copy.deepcopy(compressed["model"]))
            actual_output = reloaded.call(self.coord, self.atype)
            for key, expected_val in expected_output.items():
                np.testing.assert_allclose(
                    actual_output[key], expected_val, rtol=0.0, atol=1e-10
                )


if __name__ == "__main__":
    unittest.main()
