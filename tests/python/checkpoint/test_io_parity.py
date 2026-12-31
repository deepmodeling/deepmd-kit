# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    ClassVar,
)

import numpy as np

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.serialization import (
    load_dp_model,
    save_dp_model,
)
from deepmd.infer import (
    DeepEval,
)

from ...cases.data.water import (
    water_inputs,
)
from ..support.serialization import (
    INSTALLED_TORCH,
)


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestDeepPot(unittest.TestCase):
    fitting: ClassVar[dict] = {"type": "ener", "atom_ener": []}
    options: ClassVar[dict] = {}

    def setUp(self) -> None:
        model_def_script = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [20, 20],
                "rcut_smth": 0.50,
                "rcut": 6.00,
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
                **self.fitting,
            },
            **self.options,
        }
        model = get_model(copy.deepcopy(model_def_script))
        self.data = {
            "model": model.serialize(),
            "model_def_script": model_def_script,
            "lower_input_kind": "graph",
            "bounded_neighbors": True,
        }

    def test_deep_eval(self) -> None:
        """Reload a checkpoint and a NumPy record with the same weights."""
        import torch

        from deepmd.execution.bindings.records import (
            deserialize_export_model,
        )
        from deepmd.execution.bindings.state import (
            ModelState,
        )
        from deepmd.export.serialization import (
            serialize_from_file,
        )

        self.coords, self.atype, self.box = water_inputs()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        portable = str(Path(directory.name) / "model.dp")
        checkpoint = str(Path(directory.name) / "model.pt")
        save_dp_model(portable, self.data)
        network = deserialize_export_model(self.data)
        state = ModelState(network, self.data["model_def_script"])
        torch.save(state.state_dict(), checkpoint)
        records = (load_dp_model(portable), serialize_from_file(checkpoint))
        for record in records:
            for key, value in self.data.items():
                np.testing.assert_equal(record[key], value, err_msg=key)

        params = {}
        with DeepEval(portable) as reference, DeepEval(checkpoint) as runtime:
            for model in (reference, runtime):
                np.testing.assert_equal(model.serialize(), self.data["model"])
                self.assertEqual(
                    model.get_model_def_script(), self.data["model_def_script"]
                )
            if nf := reference.get_dim_fparam():
                params["fparam"] = np.arange(1, nf + 1, dtype=np.float64)[None]
            if na := reference.get_dim_aparam():
                params["aparam"] = np.arange(
                    self.atype.shape[1] * na, dtype=np.float64
                ).reshape(1, -1, na)
            for box in (self.box, None):
                inputs = (self.coords, box, self.atype)
                with self.subTest(periodic=box is not None):
                    expected = self._predictions(reference, inputs, params)
                    actual = self._predictions(runtime, inputs, params)
                    if self.fitting["type"] == "ener":
                        self._check_derivatives(expected, actual)
                        fields = (0, 3)
                    else:
                        fields = (0, 1)
                    for idx in fields:
                        self.assertTrue(np.isfinite(actual[idx]).all())
                        np.testing.assert_allclose(
                            expected[idx], actual[idx], rtol=1e-12, atol=1e-12
                        )

    def _predictions(self, model: DeepEval, inputs: tuple, params: dict) -> tuple:
        outputs = model.eval(*inputs, atomic=True, **params)
        global_outputs = model.eval(*inputs, **params)
        energy = self.fitting["type"] == "ener"
        self.assertEqual(len(outputs), 5 if energy else 2)
        self.assertEqual(len(global_outputs), 3 if energy else 1)
        for idx, value in enumerate(global_outputs):
            np.testing.assert_allclose(value, outputs[idx], rtol=1e-12, atol=1e-12)
        return outputs

    def _check_derivatives(self, expected: tuple, actual: tuple) -> None:
        """Check translation invariance and the sum of the atomic virials."""
        for idx in (1, 2, 4):
            self.assertTrue(np.isnan(expected[idx]).all())
            self.assertTrue(np.isfinite(actual[idx]).all())
        np.testing.assert_allclose(actual[1].sum(axis=1), 0.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            actual[4].sum(axis=1), actual[2], rtol=1e-12, atol=1e-12
        )


class TestDeepPotFparamAparam(TestDeepPot):
    fitting: ClassVar[dict] = {
        **TestDeepPot.fitting,
        "numb_fparam": 2,
        "numb_aparam": 2,
    }


class TestDeepPotPairExclude(TestDeepPot):
    """Check that both model files preserve pair exclusions."""

    options: ClassVar[dict] = {"pair_exclude_types": [[0, 1]]}


class TestDeepProperty(TestDeepPot):
    fitting: ClassVar[dict] = {
        "type": "property",
        "property_name": "foo",
        "task_dim": 3,
        "distinguish_types": True,
    }
