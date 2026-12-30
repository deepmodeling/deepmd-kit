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

from deepmd.backend.backend import (
    Backend,
)
from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.infer.deep_eval import (
    DeepEval,
)

from ...utils import (
    DP_TEST_TF2_ONLY,
)


def _model_data(data: dict) -> dict:
    """Extract the portable fields from a backend's model dictionary."""
    metadata = {
        "backend",
        "tf_version",
        "pt_version",
        "jax_version",
        "@variables",
        "software",
        "version",
        "time",
    }
    return {key: value for key, value in data.items() if key not in metadata}


class TestDeepPot(unittest.TestCase):
    fitting: ClassVar[dict] = {"type": "ener", "atom_ener": []}
    options: ClassVar[dict] = {}
    skip_backends: ClassVar[set[str]] = set()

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
            "backend": "test",
            "model_def_script": model_def_script,
            "lower_input_kind": "nlist",
        }

    def test_deep_eval(self) -> None:
        self.coords = np.array(
            [
                12.83,
                2.56,
                2.18,
                12.09,
                2.87,
                2.74,
                00.25,
                3.32,
                1.68,
                3.36,
                3.00,
                1.81,
                3.51,
                2.51,
                2.60,
                4.27,
                3.22,
                1.56,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, -1, 3)
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32).reshape(1, -1)
        self.box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, 9)
        natoms = self.atype.shape[1]
        nframes = self.atype.shape[0]
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        prefix = str(Path(directory.name) / "model")
        rets = []
        rets_atomic = []
        rets_nopbc = []
        rets_nopbc_atomic = []
        for backend_name, suffix_idx in (
            # unfortunately, jax2tf cannot work with tf v1 behaviors
            ("jax", 2) if DP_TEST_TF2_ONLY else ("tensorflow", 0),
            ("tf2", 0) if DP_TEST_TF2_ONLY else (None, None),
            ("pytorch", 0),
            ("dpmodel", 0),
            ("jax", 0) if DP_TEST_TF2_ONLY else (None, None),
        ):
            if backend_name is None or backend_name in self.skip_backends:
                continue
            backend = Backend.get_backend(backend_name)()
            if not backend.is_available():
                continue
            model_file = prefix + backend.suffixes[suffix_idx]
            backend.deserialize_hook(model_file, copy.deepcopy(self.data))
            deep_eval = DeepEval(model_file)
            self.assertIsInstance(deep_eval.get_model_def_script(), dict)
            if not model_file.endswith((".savedmodel", ".savedmodeltf")):
                # SavedModel formats store an executable graph, not a lossless model dict.
                serialized_data = backend.serialize_hook(model_file)
                np.testing.assert_equal(
                    _model_data(serialized_data), _model_data(self.data)
                )
                np.testing.assert_equal(deep_eval.serialize(), serialized_data["model"])
            if deep_eval.get_dim_fparam() > 0:
                fparam = np.ones((nframes, deep_eval.get_dim_fparam()))
            else:
                fparam = None
            if deep_eval.get_dim_aparam() > 0:
                aparam = np.ones((nframes, natoms, deep_eval.get_dim_aparam()))
            else:
                aparam = None
            # Paddle is absent from the loop above because its frozen .json
            # reader rejects fparam/aparam. A dedicated adapter test executes
            # its normalization path without relying on that frozen format.
            if deep_eval.get_dim_fparam() > 0 or deep_eval.get_dim_aparam() > 0:
                self._assert_backend_parameter_shorthand(model_file, deep_eval)
            ret = deep_eval.eval(
                self.coords,
                self.box,
                self.atype,
                fparam=fparam,
                aparam=aparam,
            )
            # the non-atomic eval returns exactly the global outputs; the atomic
            # eval appends the per-atom outputs. Split by that count so this
            # generalizes across model types (energy: 3 global, property: 1).
            n_global = len(ret)
            rets.append(ret)
            ret = deep_eval.eval(
                self.coords,
                self.box,
                self.atype,
                fparam=fparam,
                aparam=aparam,
                atomic=True,
            )
            rets.append(ret[:n_global])
            rets_atomic.append(ret[n_global:])
            ret = deep_eval.eval(
                self.coords,
                None,
                self.atype,
                fparam=fparam,
                aparam=aparam,
            )
            rets_nopbc.append(ret)
            ret = deep_eval.eval(
                self.coords,
                None,
                self.atype,
                fparam=fparam,
                aparam=aparam,
                atomic=True,
            )
            rets_nopbc.append(ret[:n_global])
            rets_nopbc_atomic.append(ret[n_global:])

        for rets_idx, rets_x in enumerate(
            (rets, rets_atomic, rets_nopbc, rets_nopbc_atomic)
        ):
            for idx, ret in enumerate(rets_x[1:]):
                for vv1, vv2 in zip(rets_x[0], ret, strict=True):
                    if np.isnan(vv2).all():
                        # expect all nan if not supported
                        continue
                    np.testing.assert_allclose(
                        vv1,
                        vv2,
                        rtol=1e-12,
                        atol=1e-12,
                        err_msg=f"backend {idx + 1} for rets_idx {rets_idx}",
                    )

    def _assert_backend_parameter_shorthand(
        self, model_file: str, deep_eval: DeepEval
    ) -> None:
        """Compare backend-direct shorthand with explicit frame-major inputs.

        Calling ``deep_eval.deep_eval`` deliberately bypasses the public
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
        reference_backend = DeepEval(model_file, auto_batch_size=False).deep_eval
        for params, explicit_params, case_name in cases:
            # Run the shorthand/full input first on a fresh auto-batcher so a
            # GPU runner cannot grow the batch size on a preceding reference
            # call and silently stop exercising the split path.
            backend = DeepEval(model_file, auto_batch_size=natoms).deep_eval
            actual = backend.eval(
                coords,
                boxes,
                atom_types,
                **params,
            )
            expected = reference_backend.eval(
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
                msg=f"backend-direct {case_name} outputs collapsed across frames",
            )
            for name in actual:
                np.testing.assert_allclose(
                    actual[name],
                    expected[name],
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                    err_msg=f"backend-direct {case_name} output {name}",
                )

        # Each declared parameter must affect the energy at fixed geometry.
        baseline = reference_backend.eval(
            self.coords, self.box, self.atype, **shared_params
        )
        for parameter, value in shared_params.items():
            with self.subTest(parameter=parameter, model_file=model_file):
                changed_params = {**shared_params, parameter: np.asarray(value) + 0.5}
                changed = reference_backend.eval(
                    self.coords, self.box, self.atype, **changed_params
                )
                self.assertFalse(
                    np.allclose(baseline[frame_key], changed[frame_key]),
                    msg=f"backend-direct energy ignores {parameter}",
                )


class TestDeepPotFparamAparam(TestDeepPot):
    fitting: ClassVar[dict] = {
        **TestDeepPot.fitting,
        "numb_fparam": 2,
        "numb_aparam": 2,
    }


@unittest.skipUnless(DP_TEST_TF2_ONLY, "Pair exclusion requires TF2.")
class TestDeepPotPairExclude(TestDeepPot):
    """Compare pair exclusions across the native and SavedModel paths."""

    options: ClassVar[dict] = {"pair_exclude_types": [[0, 1]]}


class TestDeepProperty(TestDeepPot):
    fitting: ClassVar[dict] = {
        "type": "property",
        "property_name": "foo",
        "task_dim": 3,
    }
    skip_backends: ClassVar[set[str]] = {"tensorflow"}
