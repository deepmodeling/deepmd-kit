# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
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

from deepmd.common import (
    make_default_mesh,
)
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

from ...utils import (
    CI,
    TEST_DEVICE,
)
from ..common import (
    INSTALLED_JAX,
    INSTALLED_PD,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
)

if INSTALLED_PT:
    from deepmd.pt.utils.utils import to_numpy_array as torch_to_numpy
    from deepmd.pt_expt.runtime.tensor import to_torch_tensor as numpy_to_torch
if INSTALLED_TF:
    from deepmd.tf.env import (
        GLOBAL_TF_FLOAT_PRECISION,
        tf,
    )
if INSTALLED_TF2:
    import tensorflow as tf
if INSTALLED_JAX:
    from deepmd.jax.common import to_jax_array as numpy_to_jax
    from deepmd.jax.env import (
        jnp,
    )
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.common import to_torch_array as pt_expt_numpy_to_torch
if INSTALLED_PD:
    from deepmd.pd.utils.utils import to_numpy_array as paddle_to_numpy
    from deepmd.pd.utils.utils import to_paddle_tensor as numpy_to_paddle


class ModelTest:
    """Useful utilities for model tests."""

    @unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
    def test_dp_consistent_with_ref(self) -> None:
        """Model tests can use a differentiable backend as their reference."""
        if self.skip_dp:
            self.skipTest("Unsupported backend")
        self._check_reference(self.RefBackend.DP, self.dp_class, self.eval_dp)

    def build_tf_model(
        self, obj, natoms, coords, atype, box, suffix, ret_key: str = "energy"
    ):
        t_coord = tf.placeholder(
            GLOBAL_TF_FLOAT_PRECISION, [None, None, None], name="i_coord"
        )
        t_type = tf.placeholder(tf.int32, [None, None], name="i_type")
        t_natoms = tf.placeholder(tf.int32, natoms.shape, name="i_natoms")
        t_box = tf.placeholder(GLOBAL_TF_FLOAT_PRECISION, [None, 9], name="i_box")
        t_mesh = tf.placeholder(tf.int32, [None], name="i_mesh")
        ret = obj.build(
            t_coord,
            t_type,
            t_natoms,
            t_box,
            t_mesh,
            {},
            suffix=suffix,
        )
        if ret_key == "energy":
            ret_list = [
                ret["energy"],
                ret["atom_ener"],
                ret["force"],
                ret["virial"],
                ret["atom_virial"],
            ]
        elif ret_key == "dos":
            ret_list = [
                ret["dos"],
                ret["atom_dos"],
            ]
        elif ret_key == "dipole":
            ret_list = [
                ret["global_dipole"],
                ret["dipole"],
            ]
        elif ret_key == "polar":
            ret_list = [
                ret["global_polar"],
                ret["polar"],
            ]
        else:
            raise NotImplementedError
        return ret_list, {
            t_coord: coords,
            t_type: atype,
            t_natoms: natoms,
            t_box: box,
            t_mesh: make_default_mesh(True, False),
        }

    def eval_dp_model(self, dp_obj: Any, natoms, coords, atype, box) -> Any:
        return dp_obj(coords, atype, box=box)

    def eval_pt_model(self, pt_obj: Any, natoms, coords, atype, box) -> Any:
        return {
            kk: torch_to_numpy(vv)
            for kk, vv in pt_obj(
                numpy_to_torch(coords),
                numpy_to_torch(atype),
                box=numpy_to_torch(box),
                do_atomic_virial=True,
            ).items()
        }

    def eval_pt_expt_model(self, pt_expt_obj: Any, natoms, coords, atype, box) -> Any:
        coord_tensor = pt_expt_numpy_to_torch(coords)
        coord_tensor.requires_grad_(True)
        return {
            kk: vv.detach().cpu().numpy()
            for kk, vv in pt_expt_obj(
                coord_tensor,
                pt_expt_numpy_to_torch(atype),
                box=pt_expt_numpy_to_torch(box),
                do_atomic_virial=True,
            ).items()
        }

    def eval_tf2_model(self, tf2_obj: Any, natoms, coords, atype, box) -> Any:
        del natoms
        return {
            kk: vv.numpy() if isinstance(vv, tf.Tensor) else to_numpy_array(vv)
            for kk, vv in tf2_obj(
                coords,
                atype,
                box=box,
                do_atomic_virial=True,
            ).items()
        }

    def eval_jax_model(self, jax_obj: Any, natoms, coords, atype, box) -> Any:
        def assert_jax_array(arr):
            assert isinstance(arr, jnp.ndarray) or arr is None
            return arr

        return {
            kk: to_numpy_array(assert_jax_array(vv))
            for kk, vv in jax_obj(
                numpy_to_jax(coords),
                numpy_to_jax(atype),
                box=numpy_to_jax(box),
                do_atomic_virial=True,
            ).items()
        }

    def eval_pd_model(self, pd_obj: Any, natoms, coords, atype, box) -> Any:
        return {
            kk: paddle_to_numpy(vv)
            for kk, vv in pd_obj(
                numpy_to_paddle(coords),
                numpy_to_paddle(atype),
                box=numpy_to_paddle(box),
                do_atomic_virial=True,
            ).items()
        }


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
        pt = self.pt_model
        exported = self.pt_expt_model
        translated = dp.translated_output_def()
        for model in (pt, exported):
            other = model.translated_output_def()
            self.assertEqual(translated.keys(), other.keys())
            for key, output in translated.items():
                self.assertEqual(output.shape, other[key].shape)
            self.assertEqual(dp.get_model_def_script(), model.get_model_def_script())
            self.assertEqual(dp.get_min_nbor_dist(), model.get_min_nbor_dist())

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
    return {key: numpy_to_torch(value) for key, value in sample.items()}


class OutputStatTest(ModelAPITest):
    """Check absolute and residual fitting and the bias-based observed type list."""

    output_size = 1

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

        pt_sample = _torch_sample(sample)
        for mode in ("set-by-statistic", "change-by-statistic"):
            before = to_numpy_array(self.dp_model.get_out_bias()).copy()
            self.dp_model.change_out_bias([sample], bias_adjust_mode=mode)
            self.pt_model.change_out_bias([pt_sample], bias_adjust_mode=mode)
            self.pt_expt_model.change_out_bias([sample], bias_adjust_mode=mode)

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
            for model in (self.pt_model, self.pt_expt_model):
                np.testing.assert_allclose(
                    bias, to_numpy_array(model.get_out_bias()), rtol=1e-10, atol=1e-10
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
            for name, model, data in (
                ("dp", self.dp_model, sample),
                ("pt", self.pt_model, _torch_sample(sample)),
                ("pt_expt", self.pt_expt_model, sample),
            ):
                path = root / name
                model.atomic_model.compute_or_load_out_stat([data], stat_file_path=path)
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
                self.assertEqual(set(saved["dp"]), set(saved["pt"]))
                self.assertEqual(set(saved["dp"]), set(saved["pt_expt"]))
                for key, dataset in saved["dp"].items():
                    expected_data = dataset[...]
                    for name in ("pt", "pt_expt"):
                        np.testing.assert_allclose(
                            saved[name][key][...],
                            expected_data,
                            rtol=1e-10,
                            atol=1e-10,
                            err_msg=f"{name} saved statistics differ for {key}",
                        )


class StandardModelAPITest(OutputStatTest):
    """Compare model metadata, bias updates and atomic outputs for each fitting head."""

    descriptor: ClassVar[dict] = {
        "rcut_smth": 1.8,
        "neuron": [2, 4, 8],
        "axis_neuron": 8,
    }
    fitting: ClassVar[dict]
    pt_class: type
    pt_expt_class: type

    def setUp(self) -> None:
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [20, 20],
                    "rcut": 6.0,
                    "resnet_dt": False,
                    "precision": "float64",
                    "type_one_side": True,
                    "seed": 1,
                    **self.descriptor,
                },
                "fitting_net": {
                    "neuron": [4, 4, 4],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                    "numb_fparam": 2,
                    "numb_aparam": 3,
                    "default_fparam": [0.5, -0.3],
                    **self.fitting,
                },
            },
            trim_pattern="_*",
        )
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.pt_model = self.pt_class.deserialize(serialized)
        self.pt_expt_model = self.pt_expt_class.deserialize(serialized)

        self.coords, self.atype, self.box = _water_inputs()

    def test_update_sel(self) -> None:
        """Resolve automatic neighbor counts through each backend's model registry."""
        from unittest.mock import (
            patch,
        )

        from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
        from deepmd.dpmodel.neighbor.update_sel import UpdateSel as UpdateSelDP
        from deepmd.pt.model.model import BaseModel as BaseModelPT
        from deepmd.pt.utils.update_sel import UpdateSel as UpdateSelPT
        from deepmd.pt_expt.model import BaseModel as BaseModelPTExpt
        from deepmd.pt_expt.neighbor.selection import UpdateSel as UpdateSelPTExpt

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
            (BaseModelPT, UpdateSelPT),
            (BaseModelPTExpt, UpdateSelPTExpt),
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
        for model in (self.dp_model, self.pt_model):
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
        self.assertEqual(self.dp_model.get_rcut(), self.pt_model.get_rcut())
        dp_val = self.dp_model.get_default_fparam()
        pt_val = torch_to_numpy(self.pt_model.get_default_fparam())
        np.testing.assert_allclose(dp_val, pt_val, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(dp_val, [0.5, -0.3], rtol=1e-10, atol=1e-10)

    def test_output_bias(self) -> None:
        dp_bias = to_numpy_array(self.dp_model.get_out_bias())
        pt_bias = torch_to_numpy(self.pt_model.get_out_bias())
        np.testing.assert_allclose(dp_bias, pt_bias, rtol=1e-10, atol=1e-10)
        self.assertEqual(dp_bias.shape[1], 2)
        self.assertGreater(dp_bias.shape[0], 0)
        new_bias = dp_bias + 1.0
        self.dp_model.set_out_bias(new_bias)
        self.pt_model.set_out_bias(numpy_to_torch(new_bias))
        for value in (
            to_numpy_array(self.dp_model.get_out_bias()),
            torch_to_numpy(self.pt_model.get_out_bias()),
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
        pt = self.pt_class
        expt = self.pt_expt_class
        for model, reference in (
            (original, donor),
            (pt.deserialize(source), pt.deserialize(extra)),
            (expt.deserialize(source), expt.deserialize(extra)),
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

    def test_forward_common_atomic(self) -> None:
        dp_def = self.dp_model.atomic_output_def()
        pt_def = self.pt_model.atomic_output_def()
        self.assertEqual(dp_def.keys(), pt_def.keys())
        for key in dp_def.keys():
            self.assertEqual(dp_def[key].shape, pt_def[key].shape)

        coord, atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coords, self.atype, 6.0, [20, 20], box=self.box
        )
        dp_nlist = self.dp_model.format_nlist(coord, atype, nlist)
        pt_coord = numpy_to_torch(coord)
        pt_atype = numpy_to_torch(atype)
        pt_list = numpy_to_torch(nlist)
        pt_nlist = self.pt_model.format_nlist(pt_coord, pt_atype, pt_list)
        np.testing.assert_equal(dp_nlist, torch_to_numpy(pt_nlist))

        rng = np.random.default_rng(42)
        aparam = rng.normal(size=(1, self.atype.shape[1], 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        dp_ret = self.dp_model.atomic_model.forward_common_atomic(
            coord, atype, nlist, mapping=mapping, aparam=aparam
        )
        pt_ret = self.pt_model.atomic_model.forward_common_atomic(
            pt_coord,
            pt_atype,
            pt_list,
            mapping=numpy_to_torch(mapping),
            aparam=numpy_to_torch(aparam),
        )
        # Compare the common keys
        common_keys = set(dp_ret.keys()) & set(pt_ret.keys())
        self.assertTrue(len(common_keys) > 0)
        for key in common_keys:
            if dp_ret[key] is not None and pt_ret[key] is not None:
                np.testing.assert_allclose(
                    dp_ret[key],
                    torch_to_numpy(pt_ret[key]),
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"Mismatch in forward_common_atomic key '{key}'",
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

    def _build_models(self, data: dict, pt_class: type, expt_class: type) -> None:
        self.dp_model = get_model_dp(data)
        initial = self.dp_model.serialize()
        self.pt_model = pt_class.deserialize(initial)
        self.pt_expt_model = expt_class.deserialize(initial)
        # Serialized arrays may share the storage modified by statistics.
        self._initial = deepcopy(initial)

    def _check_forward(self) -> None:
        reference = self._eval_dp()
        for name, result in (
            ("pt", self._eval_pt()),
            ("pt_expt", self._eval_pt_expt()),
        ):
            for key in self.output_keys:
                np.testing.assert_allclose(
                    reference[key],
                    result[key],
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"{name} forward mismatch in {key}",
                )

    def _check_statistics(
        self, sample: dict, pt_sample: dict, expt_sample: dict
    ) -> dict:
        self._check_forward()
        computed, loaded = {}, {}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = _stat_file(Path(tmpdir) / "stats.h5")
            for name, model, data in (
                ("dp", self.dp_model, sample),
                ("pt", self.pt_model, pt_sample),
                ("pt_expt", self.pt_expt_model, expt_sample),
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
            compare_variables_recursive(states["dp"], states["pt"])
            compare_variables_recursive(states["dp"], states["pt_expt"])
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
        self._build_models(data, self.pt_class, self.pt_expt_class)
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
        pt_sample = _torch_sample(sample)
        if not self.fparam_in_data:
            # PT omits missing fparam, while dpmodel retains zero-padded rows.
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
        state = self._check_statistics(sample, pt_sample, sample)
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

    def _eval_pt(self) -> dict:
        return {
            kk: torch_to_numpy(vv)
            for kk, vv in self.pt_model(
                numpy_to_torch(self.coords),
                numpy_to_torch(self.atype),
                box=numpy_to_torch(self.box),
                aparam=numpy_to_torch(self.eval_aparam),
                do_atomic_virial=True,
            ).items()
        }

    def _eval_pt_expt(self) -> dict:
        coord_t = pt_expt_numpy_to_torch(self.coords)
        coord_t.requires_grad_(True)
        return {
            k: v.detach().cpu().numpy()
            for k, v in self.pt_expt_model(
                coord_t,
                pt_expt_numpy_to_torch(self.atype),
                box=pt_expt_numpy_to_torch(self.box),
                aparam=pt_expt_numpy_to_torch(self.eval_aparam),
                do_atomic_virial=True,
            ).items()
        }
