# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
    ClassVar,
)

import h5py
import numpy as np

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.config.factory import get_model as get_model_dp
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.stats.cache import (
    StatFileSpec,
    open_stat_file,
)

from ...cases.data.graphs import (
    FixedNeighbors,
)
from ...cases.data.water import (
    water_inputs,
)
from .serialization import (
    INSTALLED_TORCH,
    PortableRecordTest,
)

if INSTALLED_TORCH:
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )


def attention_energy_config(seed: int) -> dict:
    """Use a common attention backbone for blended and tabulated potentials."""
    return {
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
            "activation_function": "tanh",
            "normalize": False,
            "temperature": 1.0,
            "set_davg_zero": True,
            "type_one_side": True,
            "seed": seed,
        },
        "fitting_net": {
            "neuron": [5, 5],
            "resnet_dt": True,
            "precision": "float64",
            "seed": seed,
        },
    }


class ModelTest(PortableRecordTest):
    """Compare the physical predictions exposed by both model readers."""

    strict_arrays = False
    output_keys = ("energy", "atom_energy")

    def setUp(self) -> None:
        self.coords, self.atype, self.box = water_inputs()

    def pass_data_to_cls(self, cls: type, data: dict) -> Any:
        model = get_model_dp(data)
        self.assertIsInstance(model, cls)
        return model

    def eval_dp(self, model: Any) -> dict:
        return model(self.coords, self.atype, box=self.box)

    def eval_torch(self, model: Any) -> dict:
        result = model(
            to_torch_tensor(self.coords),
            to_torch_tensor(self.atype),
            box=to_torch_tensor(self.box),
            request=frozenset(self.output_keys),
        )
        return {key: to_numpy_array(result[key]) for key in self.output_keys}

    def extract_ret(self, ret: dict) -> dict:
        return {key: ret[key] for key in self.output_keys}


def _variables(state: Any, path: str = "") -> dict[str, np.ndarray | None]:
    """Collect all variable paths, including weights inside lists of submodels."""
    result = {}
    if isinstance(state, dict):
        for key, value in state.items():
            if key == "@variables":
                result.update(
                    {f"{path}/{name}": array for name, array in value.items()}
                )
            else:
                result.update(_variables(value, f"{path}/{key}"))
    elif isinstance(state, (list, tuple)):
        for index, value in enumerate(state):
            result.update(_variables(value, f"{path}/{index}"))
    return result


class ModelAPITest:
    """Check model output definitions for a shared set of serialized weights."""

    output_name = "energy"
    output_keys = ("energy", "atom_energy")
    has_grad = True

    def test_output_definitions(self) -> None:
        dp = self.dp_model
        pt = self.torch_model
        translated = dp.translated_output_def()
        for reference, actual in (
            (translated, pt.translated_output_def()),
            (dp.model_output_def(), pt.model_output_def()),
        ):
            self.assertEqual(
                {name: output.shape for name, output in reference.items()},
                {name: output.shape for name, output in actual.items()},
            )
        self.assertEqual(dp.get_type_map(), pt.get_type_map())
        self.assertEqual(dp.get_dim_fparam(), pt.get_dim_fparam())
        self.assertEqual(dp.get_dim_aparam(), pt.get_dim_aparam())
        self.assertEqual(dp.get_sel_type(), pt.get_sel_type())
        self.assertEqual(dp.get_nsel(), pt.get_nsel())
        self.assertEqual(dp.get_model_def_script(), pt.get_model_def_script())
        self.assertEqual(dp.get_min_nbor_dist(), pt.get_min_nbor_dist())

        self.assertEqual(dp.model_output_type(), pt.model_output_type())
        for key in self.output_keys:
            self.assertIn(key, translated)
        for model in (dp, pt):
            self.assertEqual(model.do_grad_r(self.output_name), self.has_grad)
            self.assertEqual(model.do_grad_c(self.output_name), self.has_grad)


def _no_sampling() -> list[dict]:
    raise AssertionError("Loading saved statistics must not sample training data")


def _torch_sample(sample: dict) -> dict:
    return {key: to_torch_tensor(np.asarray(value)) for key, value in sample.items()}


class OutputStatTest(ModelAPITest):
    """Compare atomic outputs, fitted statistics and the observed element list."""

    output_size = 1

    def test_forward_common_atomic(self) -> None:
        """Compare selected image edges and the independent slot and graph equations."""
        dp_def = self.dp_model.atomic_output_def()
        pt_def = self.torch_model.atomic_output_def()
        self.assertEqual(
            {name: output.shape for name, output in dp_def.items()},
            {name: output.shape for name, output in pt_def.items()},
        )
        self.assertEqual(np.prod(dp_def[self.output_name].shape), self.output_size)

        dp_atomic = self.dp_model.atomic_model
        pt_atomic = self.torch_model.atomic_model
        coord, atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coords,
            self.atype,
            dp_atomic.get_rcut(),
            dp_atomic.get_sel(),
            mixed_types=dp_atomic.mixed_types(),
            box=self.box,
        )
        neighbors = FixedNeighbors(coord, atype, nlist, mapping)
        aparam = None
        if width := dp_atomic.get_dim_aparam():
            rng = np.random.default_rng(42)
            aparam = rng.normal(size=(*self.atype.shape, width)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            )
        reference, types = neighbors.graph(dp_atomic, np.asarray)
        graph, flat_types = neighbors.graph(pt_atomic, to_torch_tensor)
        np.testing.assert_array_equal(types, to_numpy_array(flat_types))
        for key in ("n_node", "edge_index", "edge_mask", "edge_vec"):
            np.testing.assert_array_equal(
                getattr(reference, key), to_numpy_array(getattr(graph, key))
            )
        expected = dp_atomic.forward_common_atomic(
            neighbors.positions,
            neighbors.types,
            neighbors.slots,
            mapping=neighbors.owners,
            aparam=aparam,
        )
        actual = pt_atomic(
            graph,
            flat_types,
            aparam=to_torch_tensor(aparam.reshape(-1, aparam.shape[-1]))
            if aparam is not None
            else None,
        )
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            if value is None:
                assert actual[key] is None
                continue
            np.testing.assert_allclose(
                value.reshape(len(types), *value.shape[2:]),
                to_numpy_array(actual[key]),
                rtol=1e-10,
                atol=1e-10,
                err_msg=key,
            )

    def test_set_case_embd(self) -> None:
        """Both runtimes must respond to changes of the fitting case index."""
        data = deepcopy(self.config)
        data["fitting_net"].update(
            dim_case_embd=3, numb_fparam=0, numb_aparam=0, default_fparam=None
        )
        model = get_model_dp(data)
        runtime = type(self.torch_model).deserialize(model.serialize())
        outputs = []
        for index in (0, 1):
            model.set_case_embd(index)
            runtime.set_case_embd(index)
            reference = model(self.coords, self.atype, box=self.box)
            result = runtime(
                to_torch_tensor(self.coords),
                to_torch_tensor(self.atype),
                box=to_torch_tensor(self.box),
                request=frozenset(self.output_keys),
            )
            for key in self.output_keys:
                np.testing.assert_allclose(
                    reference[key],
                    to_numpy_array(result[key]),
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"Case {index} differs in {key}",
                )
            outputs.append(reference[self.output_keys[0]])
        self.assertFalse(np.allclose(*outputs))

    def _output_sample(self, atype: np.ndarray) -> dict:
        nframes, nloc = atype.shape
        ntypes = self.dp_model.get_ntypes()
        counts = (atype[..., None] == np.arange(ntypes)).sum(axis=1)
        natoms = np.full((nframes, 2), nloc)
        rng = np.random.default_rng(123)
        return {
            "coord": np.tile(self.coords, (nframes, 1, 1)),
            "atype": atype,
            "atype_ext": atype,
            "box": np.tile(self.box.reshape(1, 3, 3), (nframes, 1, 1)),
            "natoms": np.column_stack((natoms, counts)).astype(np.int32),
            self.output_name: rng.normal(size=(nframes, self.output_size)),
            f"find_{self.output_name}": np.float32(1.0),
        }

    def test_change_out_bias(self) -> None:
        atype = np.array([[0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 1, 1]], dtype=np.int32)
        sample = self._output_sample(atype)
        rng = np.random.default_rng(42)
        nframes, nloc = atype.shape
        if nfparam := self.dp_model.get_dim_fparam():
            sample["fparam"] = rng.normal(size=(nframes, nfparam)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            )
        if naparam := self.dp_model.get_dim_aparam():
            sample["aparam"] = rng.normal(size=(nframes, nloc, naparam)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            )

        bias = to_numpy_array(self.dp_model.get_out_bias())
        self.assertEqual(bias.shape, (1, self.dp_model.get_ntypes(), self.output_size))
        np.testing.assert_allclose(
            bias,
            to_numpy_array(self.torch_model.get_out_bias()),
            rtol=1e-10,
            atol=1e-10,
        )
        for mode in ("set-by-statistic", "change-by-statistic"):
            before = to_numpy_array(self.dp_model.get_out_bias()).copy()
            self.dp_model.change_out_bias([sample], bias_adjust_mode=mode)
            self.torch_model.change_out_bias([sample], bias_adjust_mode=mode)

            bias = to_numpy_array(self.dp_model.get_out_bias())
            self.assertFalse(np.allclose(bias, before), f"{mode} left bias unchanged")
            if mode == "set-by-statistic":
                # For identical compositions, the minimum-norm bias is parallel
                # to the per-type counts and reproduces the mean frame label.
                counts = sample["natoms"][0, 2:]
                mean = sample[self.output_name].mean(axis=0)
                expected = (np.outer(counts, mean) / (counts @ counts)).astype(
                    GLOBAL_NP_FLOAT_PRECISION
                )
                np.testing.assert_allclose(bias[0], expected, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(
                bias,
                to_numpy_array(self.torch_model.get_out_bias()),
                rtol=1e-10,
                atol=1e-10,
            )

    def test_compute_or_load_out_stat(self) -> None:
        """An oxygen-only sample fixes the O bias and leaves all other rows zero."""
        nloc = self.atype.shape[1]
        sample = self._output_sample(np.zeros((2, nloc), dtype=np.int32))
        expected = np.zeros(
            (1, self.dp_model.get_ntypes(), self.output_size),
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        )
        expected[0, 0] = sample[self.output_name].mean(axis=0) / nloc
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = str(Path(tmpdir) / "stats.h5")
            models = {"dp": self.dp_model, "torch": self.torch_model}
            initial = deepcopy(self.dp_model.serialize())
            with open_stat_file(StatFileSpec(filename)) as root:
                for name, model in models.items():
                    model.atomic_model.compute_or_load_out_stat(
                        [sample], stat_file_path=root / name
                    )
                    np.testing.assert_allclose(
                        to_numpy_array(model.get_out_bias()),
                        expected,
                        rtol=1e-10,
                        atol=1e-10,
                    )
                    self.assertEqual(model.get_observed_type_list(), ["O"])

            with open_stat_file(StatFileSpec(filename, "read")) as root:
                for writer, reader in (("dp", "torch"), ("torch", "dp")):
                    restored = type(models[reader]).deserialize(deepcopy(initial))
                    restored.atomic_model.compute_or_load_out_stat(
                        _no_sampling, stat_file_path=root / writer
                    )
                    np.testing.assert_allclose(
                        to_numpy_array(restored.get_out_bias()),
                        expected,
                        rtol=1e-10,
                        atol=1e-10,
                    )
                    np.testing.assert_allclose(
                        to_numpy_array(restored.atomic_model.out_std),
                        to_numpy_array(models[writer].atomic_model.out_std),
                        rtol=1e-10,
                        atol=1e-10,
                    )
                    self.assertEqual(restored.get_observed_type_list(), ["O"])

            with h5py.File(filename, "r") as saved:
                for group in saved.values():
                    for prefix in ("bias_atom_", "std_atom_"):
                        self.assertEqual(
                            group[prefix + self.output_name].shape,
                            (self.dp_model.get_ntypes(), self.output_size),
                        )


def standard_model_config(fitting: dict, descriptor: dict | None = None) -> dict:
    """Build a deterministic two-element model for each fitting head."""
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [20, 20],
            "rcut": 6.0,
            "rcut_smth": 1.8,
            "neuron": [2, 4, 8],
            "axis_neuron": 8,
            "resnet_dt": False,
            "precision": "float64",
            "type_one_side": True,
            "seed": 1,
            **(descriptor or {}),
        },
        "fitting_net": {
            "neuron": [4, 4, 4],
            "resnet_dt": True,
            "precision": "float64",
            "seed": 1,
            **fitting,
        },
    }


class StandardModelAPITest(OutputStatTest):
    """Compare model metadata, bias updates and atomic outputs for each fitting head."""

    descriptor: ClassVar[dict] = {}
    fitting: ClassVar[dict]
    torch_class: type

    def setUp(self) -> None:
        fitting = {
            "numb_fparam": 2,
            "numb_aparam": 3,
            "default_fparam": [0.5, -0.3],
            **self.fitting,
        }
        data = model_args().normalize_value(
            standard_model_config(fitting, self.descriptor), trim_pattern="_*"
        )
        self.config = deepcopy(data)
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.torch_model = self.torch_class.deserialize(serialized)

        self.coords, self.atype, self.box = water_inputs()

    def _type_map_model(self, type_map: list[str], seed: int) -> Any:
        data = model_args().normalize_value(
            {
                "type_map": type_map,
                "descriptor": {
                    "type": "se_atten",
                    "sel": 20,
                    "rcut_smth": 0.5,
                    "rcut": 6.0,
                    "neuron": [3, 6],
                    "resnet_dt": False,
                    "axis_neuron": 2,
                    "precision": "float64",
                    "seed": seed,
                    "attn": 6,
                    "attn_layer": 0,
                },
                "fitting_net": {
                    "neuron": [4, 4, 4],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": seed,
                    **self.fitting,
                },
            },
            trim_pattern="_*",
        )
        return get_model_dp(data)

    def test_change_type_map(self) -> None:
        """Retain source statistics and use the donor only for the new element."""
        original = self._type_map_model(["O", "H"], seed=1)
        extended = ["O", "H", "Li"]
        donor = self._type_map_model(extended, seed=2)
        bias = np.empty_like(to_numpy_array(original.get_out_bias()))
        bias[:, 0, :] = 1.5
        bias[:, 1, :] = -3.7
        original.set_out_bias(bias.copy())
        if self.output_name == "energy":
            original.atomic_model.out_std[0, :, 0] = [2.0, 3.0]
            donor.atomic_model.out_bias[0, :, 0] = [4.0, 5.0, 6.0]
            donor.atomic_model.out_std[0, :, 0] = [7.0, 8.0, 9.0]
            extended_bias = np.concatenate((bias, donor.get_out_bias()[:, 2:]), axis=1)

        rng = np.random.default_rng(42)
        for model in (original, donor):
            desc = model.get_descriptor()
            mean, std = desc.get_stat_mean_and_stddev()
            desc.set_stat_mean_and_stddev(rng.random(mean.shape), rng.random(std.shape))

        # Existing rows keep their statistics even when the donor has
        # different values for the same elements.
        expected = [
            np.concatenate((current, supplied[2:]))
            for current, supplied in zip(
                original.get_descriptor().get_stat_mean_and_stddev(),
                donor.get_descriptor().get_stat_mean_and_stddev(),
                strict=True,
            )
        ]
        source = original.serialize()
        extra = donor.serialize()
        runtime = self.torch_class
        for model, reference in (
            (original, donor),
            (runtime.deserialize(source), runtime.deserialize(extra)),
        ):
            model.change_type_map(["H", "O"])
            self.assertEqual(model.get_type_map(), ["H", "O"])
            np.testing.assert_allclose(
                to_numpy_array(model.get_out_bias()),
                bias[:, ::-1],
                rtol=1e-10,
                atol=1e-10,
            )
            model.change_type_map(extended, model_with_new_type_stat=reference)
            self.assertEqual(model.get_type_map(), extended)
            if self.output_name == "energy":
                np.testing.assert_array_equal(
                    to_numpy_array(model.get_out_bias()), extended_bias
                )
                np.testing.assert_array_equal(
                    to_numpy_array(model.atomic_model.out_std)[0, :, 0], [2.0, 3.0, 9.0]
                )
            actual = model.get_descriptor().get_stat_mean_and_stddev()
            for value, target in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    to_numpy_array(value), target, rtol=1e-10, atol=1e-10
                )


class ModelStatTest:
    """Compare forward results and restore computed statistics without sampling."""

    output_keys = ("energy", "atom_energy")

    def _build_models(self, data: dict, torch_class: type) -> None:
        self.dp_model = get_model_dp(data)
        initial = self.dp_model.serialize()
        self.torch_model = torch_class.deserialize(initial)
        # Serialized arrays may share the storage modified by statistics.
        self._initial = deepcopy(initial)

    def _check_forward(self, inputs: dict[str, np.ndarray]) -> None:
        reference = self.dp_model(**inputs)
        tensors = _torch_sample(inputs)
        result = self.torch_model(**tensors, request=frozenset(self.output_keys))
        for key in self.output_keys:
            np.testing.assert_allclose(
                reference[key],
                to_numpy_array(result[key]),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"Forward mismatch in {key}",
            )

    def _check_variables(self, left: dict, right: dict) -> None:
        expected, actual = _variables(left), _variables(right)
        self.assertTrue(expected)
        self.assertEqual(expected.keys(), actual.keys())
        for path, value in expected.items():
            if value is None:
                self.assertIsNone(actual[path], path)
            else:
                self.assertEqual(np.shape(value), np.shape(actual[path]), path)
                np.testing.assert_allclose(
                    value, actual[path], rtol=1e-10, atol=1e-10, err_msg=path
                )

    def _check_statistics(
        self, sample: dict, torch_sample: dict, inputs: dict[str, np.ndarray]
    ) -> dict:
        self._check_forward(inputs)
        computed = {}
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            open_stat_file(StatFileSpec(str(Path(tmpdir) / "stats.h5"))) as root,
        ):
            for name, model, data in (
                ("dp", self.dp_model, sample),
                ("torch", self.torch_model, torch_sample),
            ):
                path = root / name
                model.compute_or_load_stat(
                    lambda data=data: [data], stat_file_path=path
                )
                computed[name] = model.serialize()
                restored = type(model).deserialize(deepcopy(self._initial))
                restored.compute_or_load_stat(_no_sampling, stat_file_path=path)
                self._check_variables(computed[name], restored.serialize())

        self._check_variables(computed["dp"], computed["torch"])
        self._check_forward(inputs)
        return computed["dp"]


def dpa3_descriptor_config() -> dict:
    """Build the two-cutoff DPA3 descriptor used for conditioning and statistics."""
    return {
        "type": "dpa3",
        "repflow": {
            "n_dim": 20,
            "e_dim": 10,
            "a_dim": 8,
            "nlayers": 3,
            "e_rcut": 6.0,
            "e_rcut_smth": 5.0,
            "e_sel": 10,
            "a_rcut": 4.0,
            "a_rcut_smth": 3.5,
            "a_sel": 8,
            "axis_neuron": 4,
            "update_angle": True,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
        },
        "precision": "float64",
        "seed": 1,
    }


class StandardModelStatTest(ModelStatTest):
    """Check DPA3 statistics for explicit and default frame parameters."""

    def setUp(self) -> None:
        pair_exclude_types, atom_exclude_types, self.fparam_in_data = self.param
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H"],
                "pair_exclude_types": pair_exclude_types,
                "atom_exclude_types": atom_exclude_types,
                "descriptor": dpa3_descriptor_config(),
                "fitting_net": {
                    **self.fitting,
                    "neuron": [10, 10],
                    "precision": "float64",
                    "seed": 1,
                    "numb_fparam": 2,
                    "default_fparam": [0.5, -0.3],
                    "numb_aparam": 3,
                },
            },
            trim_pattern="_*",
        )
        self._build_models(data, self.torch_class)
        self.coords, self.atype, self.box = water_inputs()

    def test_compute_stat(self) -> None:
        nframes, natoms = 3, 6
        rng = np.random.default_rng(42)
        atype = np.array([[0, 0, 1, 1, 1, 1]] * nframes, dtype=np.int32)
        sample = {
            "coord": rng.normal(size=(nframes, natoms, 3)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            ),
            "atype": atype,
            "atype_ext": atype,
            "box": np.tile(self.box.reshape(1, 3, 3), (nframes, 1, 1)),
            "natoms": np.array([[natoms, natoms, 2, 4]] * nframes, dtype=np.int32),
            self.output_name: rng.normal(size=(nframes, self.output_size)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            ),
            f"find_{self.output_name}": np.float32(1.0),
            "aparam": rng.normal(size=(nframes, natoms, 3)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            ),
            "find_aparam": np.float32(1.0),
        }
        if self.fparam_in_data:
            sample["fparam"] = rng.normal(size=(nframes, 2)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            )
            sample["find_fparam"] = np.float32(1.0)
        else:
            # Missing frame parameters are represented by zero-padded rows.
            sample["fparam"] = np.zeros((nframes, 2), dtype=GLOBAL_NP_FLOAT_PRECISION)
            sample["find_fparam"] = np.float32(0.0)

        expected_fparam = (
            sample["fparam"].mean(axis=0)
            if self.fparam_in_data
            else np.array([0.5, -0.3])
        )
        aparam = rng.normal(size=(1, natoms, 3)).astype(GLOBAL_NP_FLOAT_PRECISION)
        expected_aparam = sample["aparam"].mean(axis=(0, 1))
        inputs = {
            "coord": self.coords,
            "atype": self.atype,
            "box": self.box,
            "aparam": aparam,
        }
        state = self._check_statistics(sample, _torch_sample(sample), inputs)
        fit = state["fitting"]["@variables"]
        np.testing.assert_allclose(
            fit["fparam_avg"], expected_fparam, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            fit["aparam_avg"], expected_aparam, rtol=1e-10, atol=1e-10
        )
