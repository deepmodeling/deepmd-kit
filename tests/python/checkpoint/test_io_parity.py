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

from ..support.model_parity import (
    _water_inputs,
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

        self.coords, self.atype, self.box = _water_inputs()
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
            for path, model in ((portable, reference), (checkpoint, runtime)):
                np.testing.assert_equal(model.serialize(), self.data["model"])
                self.assertIsInstance(model.get_model_def_script(), dict)
                if model.get_dim_fparam() or model.get_dim_aparam():
                    self._assert_parameter_shorthand(path, model)
            if nf := reference.get_dim_fparam():
                params["fparam"] = np.ones((1, nf))
            if na := reference.get_dim_aparam():
                params["aparam"] = np.ones((1, self.atype.shape[1], na))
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

    def _assert_parameter_shorthand(self, model_file: str, deep_eval: DeepEval) -> None:
        """Compare direct shorthand with explicit frame-major inputs.

        Calling ``deep_eval.session`` deliberately bypasses the public
        ``_standard_input`` normalization. A one-frame auto-batch size also
        proves that shared per-atom parameters are expanded before the batcher
        can mistake their atom axis for a frame axis.
        """
        natoms = self.atype.shape[1]
        nframes = 2
        coords = np.concatenate((self.coords, self.coords + 0.125), axis=0)
        boxes = np.repeat(self.box, nframes, axis=0)
        boxes[1, 0] += 0.25
        atom_types = np.repeat(self.atype, nframes, axis=0)
        dim_fparam = deep_eval.get_dim_fparam()
        dim_aparam = deep_eval.get_dim_aparam()
        shared_params = {}
        full_params = {}
        frame_params = {}
        if dim_fparam:
            fparam_shared = np.linspace(0.25, -0.5, dim_fparam)
            shared_params["fparam"] = fparam_shared.tolist()
            full_params["fparam"] = np.tile(fparam_shared, (nframes, 1))
            frame_params["fparam"] = np.stack((fparam_shared, fparam_shared + 0.375))
        if dim_aparam:
            aparam_per_atom = np.linspace(0.1, 0.9, natoms * dim_aparam).reshape(
                natoms, dim_aparam
            )
            shared_params["aparam"] = aparam_per_atom
            full_params["aparam"] = np.tile(aparam_per_atom, (nframes, 1, 1))
            frame_params["aparam"] = np.stack((aparam_per_atom, aparam_per_atom + 0.2))
        all_atom_params = frame_params.copy()
        all_atom_full_params = frame_params.copy()
        if dim_aparam:
            aparam_all_atoms = np.linspace(-0.3, 0.4, dim_aparam)
            all_atom_params["aparam"] = aparam_all_atoms
            all_atom_full_params["aparam"] = np.tile(
                aparam_all_atoms, (nframes, natoms, 1)
            )

        cases = (
            (shared_params, full_params, "shared-frame-and-per-atom"),
            (all_atom_params, all_atom_full_params, "shared-all-atoms"),
            (frame_params, frame_params, "full-frame-major"),
        )
        reference = DeepEval(model_file, auto_batch_size=False).session
        for params, explicit_params, case_name in cases:
            # Run the shorthand/full input first on a fresh auto-batcher so a
            # GPU runner cannot grow the batch size on a preceding reference
            # call and silently stop exercising the split path.
            evaluator = DeepEval(model_file, auto_batch_size=natoms).session
            actual = evaluator.eval(
                coords,
                boxes,
                atom_types,
                **params,
            )
            expected = reference.eval(
                coords,
                boxes,
                atom_types,
                **explicit_params,
            )
            self.assertEqual(actual.keys(), expected.keys())
            # Distinct frame inputs must survive batching. Parameter
            # sensitivity is checked separately below at fixed geometry.
            frame_key = next(
                (key for key in ("energy_redu", "energy") if key in actual), None
            )
            self.assertIsNotNone(frame_key)
            frame_values = actual[frame_key]
            self.assertEqual(frame_values.shape[0], 2)
            self.assertFalse(
                np.allclose(frame_values[0], frame_values[1]),
                msg=f"direct {case_name} outputs collapsed across frames",
            )
            for name in actual:
                np.testing.assert_allclose(
                    actual[name],
                    expected[name],
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                    err_msg=f"direct {case_name} output {name}",
                )

        # Each declared parameter must affect the energy at fixed geometry.
        baseline = reference.eval(self.coords, self.box, self.atype, **shared_params)
        for parameter, value in shared_params.items():
            with self.subTest(parameter=parameter, model_file=model_file):
                changed_params = {**shared_params, parameter: np.asarray(value) + 0.5}
                changed = reference.eval(
                    self.coords, self.box, self.atype, **changed_params
                )
                self.assertFalse(
                    np.allclose(baseline[frame_key], changed[frame_key]),
                    msg=f"direct energy ignores {parameter}",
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
