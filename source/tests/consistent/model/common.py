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

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils.argcheck import (
    model_args,
)
from deepmd.utils.path import (
    DPPath,
)

from ...common.dpmodel.graph_cases import (
    FixedNeighbors,
)
from ..common import (
    INSTALLED_TORCH,
    CommonTest,
)

if INSTALLED_TORCH:
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )


class ModelTest(CommonTest):
    """Compare portable predictions and the full restored Torch output dictionary."""

    output_keys = ("energy", "atom_energy")

    def setUp(self) -> None:
        self.coords, self.atype, self.box = _water_inputs()

    def pass_data_to_cls(self, cls: type, data: dict) -> Any:
        model = get_model_dp(data)
        if cls is self.dp_class:
            return model
        return cls.deserialize(model.serialize())

    def eval_dp(self, model: Any) -> dict:
        return model(self.coords, self.atype, box=self.box)

    def eval_torch(self, model: Any) -> dict:
        coord = to_torch_tensor(self.coords).requires_grad_(True)
        return {
            key: to_numpy_array(value)
            for key, value in model(
                coord,
                to_torch_tensor(self.atype),
                box=to_torch_tensor(self.box),
                do_atomic_virial=True,
            ).items()
        }

    def extract_ret(self, ret: dict) -> dict:
        return {key: ret[key] for key in self.output_keys}


def compare_variables_recursive(
    d1: dict, d2: dict, path: str = "", rtol: float = 1e-10, atol: float = 1e-10
) -> None:
    """Recursively compare ``@variables`` sections in two serialized dicts."""
    for key in d1:
        if key not in d2:
            continue
        child_path = f"{path}/{key}" if path else key
        v1, v2 = d1[key], d2[key]
        if key == "@variables" and isinstance(v1, dict) and isinstance(v2, dict):
            for vk in v1:
                if vk not in v2:
                    continue
                a1 = np.asarray(v1[vk]) if v1[vk] is not None else None
                a2 = np.asarray(v2[vk]) if v2[vk] is not None else None
                if a1 is None and a2 is None:
                    continue
                np.testing.assert_allclose(
                    a1,
                    a2,
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"@variables mismatch at {child_path}/{vk}",
                )
        elif isinstance(v1, dict) and isinstance(v2, dict):
            compare_variables_recursive(v1, v2, child_path, rtol, atol)


class ModelAPITest:
    """Check model output definitions for a shared set of serialized weights."""

    output_name = "energy"
    has_grad = True

    def test_output_definitions(self) -> None:
        dp = self.dp_model
        pt = self.torch_model
        translated = dp.translated_output_def()
        other = pt.translated_output_def()
        self.assertEqual(translated.keys(), other.keys())
        for key, output in translated.items():
            self.assertEqual(output.shape, other[key].shape)
        self.assertEqual(dp.get_model_def_script(), pt.get_model_def_script())
        self.assertEqual(dp.get_min_nbor_dist(), pt.get_min_nbor_dist())

        dp_def = dp.model_output_def().get_data()
        pt_def = pt.model_output_def().get_data()
        self.assertEqual(dp_def.keys(), pt_def.keys())
        for key in dp_def.keys():
            self.assertEqual(dp_def[key].shape, pt_def[key].shape)
        self.assertEqual(dp.model_output_type(), pt.model_output_type())
        for model in (dp, pt):
            self.assertEqual(model.do_grad_r(self.output_name), self.has_grad)
            self.assertEqual(model.do_grad_c(self.output_name), self.has_grad)


def _water_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.array(
        [
            [12.83, 2.56, 2.18],
            [12.09, 2.87, 2.74],
            [0.25, 3.32, 1.68],
            [3.36, 3.00, 1.81],
            [3.51, 2.51, 2.60],
            [4.27, 3.22, 1.56],
        ],
        dtype=GLOBAL_NP_FLOAT_PRECISION,
    ).reshape(1, -1, 3)
    atype = np.array([[0, 1, 1, 0, 1, 1]], dtype=np.int32)
    box = np.eye(3, dtype=GLOBAL_NP_FLOAT_PRECISION).reshape(1, 9) * 13.0
    return coords, atype, box


def _stat_file(path: Path) -> DPPath:
    """Give each backend an independent group in one HDF5 file."""
    with h5py.File(path, "w"):
        pass
    return DPPath(str(path), "a")


def _no_sampling() -> list[dict]:
    raise AssertionError("Loading saved statistics must not sample training data")


def _torch_sample(sample: dict) -> dict:
    return {key: to_torch_tensor(np.asarray(value)) for key, value in sample.items()}


class OutputStatTest(ModelAPITest):
    """Compare atomic outputs, fitted statistics and the observed element list."""

    output_size = 1
    output_keys = ("energy", "atom_energy")

    def test_forward_common_atomic(self) -> None:
        """Compare selected image edges and the independent slot and graph equations."""
        dp_def = self.dp_model.atomic_output_def()
        pt_def = self.torch_model.atomic_output_def()
        self.assertEqual(dp_def.keys(), pt_def.keys())
        for key in dp_def.keys():
            self.assertEqual(dp_def[key].shape, pt_def[key].shape)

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
                to_torch_tensor(self.coords).requires_grad_(True),
                to_torch_tensor(self.atype),
                box=to_torch_tensor(self.box),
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
            filename = Path(tmpdir) / "stats.h5"
            root = _stat_file(filename)
            for name, model in (
                ("dp", self.dp_model),
                ("torch", self.torch_model),
            ):
                path = root / name
                model.atomic_model.compute_or_load_out_stat(
                    [sample], stat_file_path=path
                )
                np.testing.assert_allclose(
                    to_numpy_array(model.get_out_bias()),
                    expected,
                    rtol=1e-10,
                    atol=1e-10,
                )
                self.assertEqual(model.get_observed_type_list(), ["O"])
                model.set_out_bias(model.get_out_bias() * 0)
                model.atomic_model.compute_or_load_out_stat(
                    _no_sampling, stat_file_path=path
                )
                np.testing.assert_allclose(
                    to_numpy_array(model.get_out_bias()),
                    expected,
                    rtol=1e-10,
                    atol=1e-10,
                )

            with h5py.File(filename, "r") as saved:
                self.assertEqual(set(saved["dp"]), set(saved["torch"]))
                for key, dataset in saved["dp"].items():
                    expected_data = dataset[...]
                    np.testing.assert_allclose(
                        saved["torch"][key][...],
                        expected_data,
                        rtol=1e-10,
                        atol=1e-10,
                        err_msg=f"Saved statistics differ for {key}",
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

        self.coords, self.atype, self.box = _water_inputs()

    def test_update_sel(self) -> None:
        """Resolve automatic neighbor counts through each backend's model registry."""
        from unittest.mock import (
            patch,
        )

        from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
        from deepmd.dpmodel.neighbor.update_sel import UpdateSel as UpdateSelDP
        from deepmd.execution.neighbor.selection import UpdateSel as UpdateSelTorch
        from deepmd.model import BaseModel as BaseModelTorch

        data = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": "auto",
                "rcut_smth": 0.5,
                "rcut": 6.0,
            },
            "fitting_net": {"neuron": [4, 4, 4], **self.fitting},
        }
        expected = deepcopy(data)
        # Automatic selection adds 10% and rounds up to a multiple of four.
        expected["descriptor"]["sel"] = [12, 24]
        for model, selector in (
            (BaseModelDP, UpdateSelDP),
            (BaseModelTorch, UpdateSelTorch),
        ):
            with (
                self.subTest(backend=model.__module__),
                patch.object(selector, "get_nbor_stat", return_value=(0.5, [10, 20])),
            ):
                config = deepcopy(data)
                result, minimum = model.update_sel(None, config["type_map"], config)
                self.assertEqual(result, expected)
                self.assertEqual(minimum, 0.5)

    def test_model_metadata(self) -> None:
        for model in (self.dp_model, self.torch_model):
            self.assertIsNotNone(model.get_descriptor())
            self.assertIsNotNone(model.get_fitting_net())
            self.assertAlmostEqual(model.get_rcut(), 6.0)
            self.assertEqual(model.get_type_map(), ["O", "H"])
            self.assertEqual(model.get_ntypes(), 2)
            self.assertEqual(model.get_sel(), [20, 20])
            self.assertEqual(model.get_nsel(), 40)
            self.assertEqual(model.get_nnei(), 40)
            self.assertFalse(model.mixed_types())
            self.assertFalse(model.has_message_passing())
            self.assertFalse(model.need_sorted_nlist_for_lower())
            self.assertEqual(model.get_dim_fparam(), 2)
            self.assertEqual(model.get_dim_aparam(), 3)
            self.assertEqual(model.get_sel_type(), [0, 1])
            self.assertFalse(model.is_aparam_nall())
            self.assertTrue(model.has_default_fparam())
        self.assertEqual(self.dp_model.get_rcut(), self.torch_model.get_rcut())
        dp_val = self.dp_model.get_default_fparam()
        pt_val = to_numpy_array(self.torch_model.get_default_fparam())
        np.testing.assert_allclose(dp_val, pt_val, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(dp_val, [0.5, -0.3], rtol=1e-10, atol=1e-10)

    def test_output_bias(self) -> None:
        dp_bias = to_numpy_array(self.dp_model.get_out_bias())
        pt_bias = to_numpy_array(self.torch_model.get_out_bias())
        np.testing.assert_allclose(dp_bias, pt_bias, rtol=1e-10, atol=1e-10)
        self.assertEqual(dp_bias.shape[1], 2)
        self.assertGreater(dp_bias.shape[0], 0)
        new_bias = dp_bias + 1.0
        self.dp_model.set_out_bias(new_bias)
        self.torch_model.set_out_bias(to_torch_tensor(new_bias))
        for value in (
            to_numpy_array(self.dp_model.get_out_bias()),
            to_numpy_array(self.torch_model.get_out_bias()),
        ):
            np.testing.assert_allclose(value, new_bias, rtol=1e-10, atol=1e-10)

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
        """Reorder the bias and extend descriptor statistics for one new element."""
        original = self._type_map_model(["O", "H"], seed=1)
        extended = ["O", "H", "Li"]
        donor = self._type_map_model(extended, seed=2)
        bias = np.empty_like(to_numpy_array(original.get_out_bias()))
        bias[:, 0, :] = 1.5
        bias[:, 1, :] = -3.7
        original.set_out_bias(bias.copy())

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
            actual = model.get_descriptor().get_stat_mean_and_stddev()
            for value, target in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    to_numpy_array(value), target, rtol=1e-10, atol=1e-10
                )


MODEL_STAT_CURATED_CASES = (
    (([], []), False),
    (([], []), True),
    (([[0, 1]], [1]), False),
    (([[0, 1]], [1]), True),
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

    def _check_forward(self) -> None:
        reference = self._eval_dp()
        result = self._eval_torch()
        for key in self.output_keys:
            np.testing.assert_allclose(
                reference[key],
                result[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"Forward mismatch in {key}",
            )

    def _check_statistics(self, sample: dict, torch_sample: dict) -> dict:
        self._check_forward()
        computed, loaded = {}, {}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = _stat_file(Path(tmpdir) / "stats.h5")
            for name, model, data in (
                ("dp", self.dp_model, sample),
                ("torch", self.torch_model, torch_sample),
            ):
                path = root / name
                model.compute_or_load_stat(
                    lambda data=data: [data], stat_file_path=path
                )
                computed[name] = model.serialize()
                restored = type(model).deserialize(self._initial)
                restored.compute_or_load_stat(_no_sampling, stat_file_path=path)
                loaded[name] = restored.serialize()
                compare_variables_recursive(computed[name], loaded[name])

        for states in (computed, loaded):
            compare_variables_recursive(states["dp"], states["torch"])
        self._check_forward()
        return computed["dp"]


class StandardModelStatTest(ModelStatTest):
    """Check DPA3 statistics for explicit and default frame parameters."""

    def setUp(self) -> None:
        (pair_exclude_types, atom_exclude_types), self.fparam_in_data = self.param
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H"],
                "pair_exclude_types": pair_exclude_types,
                "atom_exclude_types": atom_exclude_types,
                "descriptor": {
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
                },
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
        self.coords, self.atype, self.box = _water_inputs()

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
        if not self.fparam_in_data:
            # Missing frame parameters are represented by zero-padded rows.
            sample["fparam"] = np.zeros((nframes, 2), dtype=GLOBAL_NP_FLOAT_PRECISION)
            sample["find_fparam"] = np.float32(0.0)

        expected_fparam = (
            sample["fparam"].mean(axis=0)
            if self.fparam_in_data
            else np.array([0.5, -0.3])
        )
        self.eval_aparam = rng.normal(size=(1, natoms, 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        expected_aparam = sample["aparam"].mean(axis=(0, 1))
        state = self._check_statistics(sample, sample)
        fit = state["fitting"]["@variables"]
        np.testing.assert_allclose(
            fit["fparam_avg"], expected_fparam, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            fit["aparam_avg"], expected_aparam, rtol=1e-10, atol=1e-10
        )

    def _eval_dp(self) -> dict:
        return self.dp_model(
            self.coords, self.atype, box=self.box, aparam=self.eval_aparam
        )

    def _eval_torch(self) -> dict:
        coord_t = to_torch_tensor(self.coords)
        coord_t.requires_grad_(True)
        return {
            k: v.detach().cpu().numpy()
            for k, v in self.torch_model(
                coord_t,
                to_torch_tensor(self.atype),
                box=to_torch_tensor(self.box),
                aparam=to_torch_tensor(self.eval_aparam),
                do_atomic_virial=True,
            ).items()
        }
