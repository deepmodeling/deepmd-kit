# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
import unittest

import numpy as np
import pytest
from packaging.version import parse as parse_version

from deepmd.tf.env import (
    GLOBAL_NP_FLOAT_PRECISION,
    tf,
)
from deepmd.tf.infer import (
    DeepPotential,
)
from deepmd.tf.utils.argcheck import (
    normalize,
)
from deepmd.tf.utils.compat import (
    update_deepmd_input,
)
from deepmd.tf.utils.data_system import (
    DeepmdDataSystem,
)
from deepmd.tf.utils.finetune import (
    replace_model_params_with_pretrained_model,
)
from deepmd.tf.utils.graph import (
    get_tensor_by_name,
)

from .common import (
    j_loader,
    run_dp,
    tests_path,
)

if GLOBAL_NP_FLOAT_PRECISION == np.float32:
    default_places = 4
else:
    default_places = 10


def _file_delete(file) -> None:
    if os.path.isdir(file):
        os.rmdir(file)
    elif os.path.isfile(file):
        os.remove(file)


def _init_models(setup_model, i):
    data_file = str(tests_path / os.path.join("finetune", "data"))
    data_file_mixed_type = str(tests_path / os.path.join("finetune", "data_mixed_type"))
    pretrained_model = str(tests_path / "pretrained_model_se_atten.pb")
    finetuned_model = str(tests_path / "finetuned_model_se_atten.pb")
    # ckpt_pretrain = str(tests_path / f"pretrain{i}.ckpt")
    # ckpt_finetune = str(tests_path / f"finetune{i}.ckpt")
    finetuned_model_mixed_type = str(
        tests_path / "finetuned_model_se_atten_mixed_type.pb"
    )
    INPUT_PRE = str(tests_path / "input_pretrain_se_atten.json")
    INPUT_FINETUNE = str(tests_path / "input_finetune_se_atten.json")
    INPUT_FINETUNE_MIX = str(tests_path / "input_finetune_se_atten_mixed_type.json")
    jdata_pre = j_loader(
        str(tests_path / os.path.join("finetune", "input_pretrain.json"))
    )
    jdata_finetune = j_loader(
        str(tests_path / os.path.join("finetune", "input_finetune.json"))
    )
    jdata_pre["training"]["training_data"]["systems"] = data_file
    jdata_pre["training"]["validation_data"]["systems"] = data_file
    # jdata_pre["training"]["save_ckpt"] = ckpt_pretrain
    setup_model(jdata_pre)

    jdata_finetune["training"]["training_data"]["systems"] = data_file
    jdata_finetune["training"]["validation_data"]["systems"] = data_file
    # jdata_finetune["training"]["save_ckpt"] = ckpt_finetune
    setup_model(jdata_finetune)
    type_map_pre = jdata_pre["model"]["type_map"]
    type_map_finetune = jdata_finetune["model"]["type_map"]
    with open(INPUT_PRE, "w") as fp:
        json.dump(jdata_pre, fp, indent=4)
    with open(INPUT_FINETUNE, "w") as fp:
        json.dump(jdata_finetune, fp, indent=4)
    jdata_finetune["training"]["training_data"]["systems"] = data_file_mixed_type
    jdata_finetune["training"]["validation_data"]["systems"] = data_file_mixed_type
    with open(INPUT_FINETUNE_MIX, "w") as fp:
        json.dump(jdata_finetune, fp, indent=4)

    ret = run_dp("dp train " + INPUT_PRE)
    np.testing.assert_equal(ret, 0, "DP train failed!")
    ret = run_dp("dp freeze -o " + pretrained_model)
    np.testing.assert_equal(ret, 0, "DP freeze failed!")
    ret = run_dp("dp train " + INPUT_FINETUNE + " -t " + pretrained_model)
    np.testing.assert_equal(ret, 0, "DP finetune failed!")
    ret = run_dp("dp freeze -o " + finetuned_model)
    np.testing.assert_equal(ret, 0, "DP freeze failed!")
    ret = run_dp("dp train " + INPUT_FINETUNE_MIX + " -t " + pretrained_model)
    np.testing.assert_equal(ret, 0, "DP finetune failed!")
    ret = run_dp("dp freeze -o " + finetuned_model_mixed_type)
    np.testing.assert_equal(ret, 0, "DP freeze failed!")

    jdata_pre = update_deepmd_input(
        jdata_pre, warning=True, dump="input_v2_compat.json"
    )
    jdata_pre = normalize(jdata_pre)
    rcut = jdata_pre["model"]["descriptor"]["rcut"]
    type_map = jdata_pre["model"]["type_map"]
    data = DeepmdDataSystem(
        systems=[data_file],
        batch_size=1,
        test_size=1,
        rcut=rcut,
        type_map=type_map,
        trn_all_set=True,
    )
    data_requirement = {
        "energy": {
            "ndof": 1,
            "atomic": False,
            "must": False,
            "high_prec": True,
            "type_sel": None,
            "repeat": 1,
            "default": 0.0,
        }
    }
    data.add_dict(data_requirement)
    return (
        INPUT_PRE,
        INPUT_FINETUNE,
        INPUT_FINETUNE_MIX,
        pretrained_model,
        finetuned_model,
        finetuned_model_mixed_type,
        type_map_pre,
        type_map_finetune,
        data,
    )


@unittest.skipIf(
    parse_version(tf.__version__) < parse_version("1.15"),
    f"The current tf version {tf.__version__} is too low to run the new testing model.",
)
class TestFinetuneSeAtten(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not parse_version(tf.__version__) < parse_version("1.15"):

            def previous_se_atten(jdata) -> None:
                jdata["model"]["descriptor"]["tebd_input_mode"] = "concat"
                jdata["model"]["descriptor"]["attn_layer"] = 2

            def stripped_model(jdata) -> None:
                jdata["model"]["descriptor"]["tebd_input_mode"] = "strip"
                jdata["model"]["descriptor"]["attn_layer"] = 2

            def compressible_model(jdata) -> None:
                jdata["model"]["descriptor"]["tebd_input_mode"] = "strip"
                jdata["model"]["descriptor"]["attn_layer"] = 0

            models = [previous_se_atten, stripped_model, compressible_model]
            INPUT_PRES = []
            INPUT_FINETUNES = []
            INPUT_FINETUNE_MIXS = []
            PRE_MODELS = []
            FINETUNED_MODELS = []
            FINETUNED_MODEL_MIXS = []
            PRE_MAPS = []
            FINETUNED_MAPS = []
            VALID_DATAS = []
            for i, model in enumerate(models):
                (
                    INPUT_PRE,
                    INPUT_FINETUNE,
                    INPUT_FINETUNE_MIX,
                    PRE_MODEL,
                    FINETUNED_MODEL,
                    FINETUNED_MODEL_MIX,
                    PRE_MAP,
                    FINETUNED_MAP,
                    VALID_DATA,
                ) = _init_models(model, i)
                INPUT_PRES.append(INPUT_PRE)
                INPUT_FINETUNES.append(INPUT_FINETUNE)
                INPUT_FINETUNE_MIXS.append(INPUT_FINETUNE_MIX)
                PRE_MODELS.append(PRE_MODEL)
                FINETUNED_MODELS.append(FINETUNED_MODEL)
                FINETUNED_MODEL_MIXS.append(FINETUNED_MODEL_MIX)
                PRE_MAPS.append(PRE_MAP)
                FINETUNED_MAPS.append(FINETUNED_MAP)
                VALID_DATAS.append(VALID_DATA)
        cls.INPUT_PRES = INPUT_PRES
        cls.INPUT_FINETUNES = INPUT_FINETUNES
        cls.INPUT_FINETUNE_MIXS = INPUT_FINETUNE_MIXS
        cls.PRE_MODELS = PRE_MODELS
        cls.FINETUNED_MODELS = FINETUNED_MODELS
        cls.FINETUNED_MODEL_MIXS = FINETUNED_MODEL_MIXS
        cls.PRE_MAPS = PRE_MAPS
        cls.FINETUNED_MAPS = FINETUNED_MAPS
        cls.VALID_DATAS = VALID_DATAS

    @classmethod
    def tearDownClass(cls) -> None:
        for i in range(len(cls.INPUT_PRES)):
            _file_delete(cls.INPUT_PRES[i])
            _file_delete(cls.INPUT_FINETUNES[i])
            _file_delete(cls.INPUT_FINETUNE_MIXS[i])
            _file_delete(cls.PRE_MODELS[i])
            _file_delete(cls.FINETUNED_MODELS[i])
            _file_delete(cls.FINETUNED_MODEL_MIXS[i])
            _file_delete("out.json")
            _file_delete("model.ckpt.meta")
            _file_delete("model.ckpt.index")
            _file_delete("model.ckpt.data-00000-of-00001")
            _file_delete("model.ckpt-0.meta")
            _file_delete("model.ckpt-0.index")
            _file_delete("model.ckpt-0.data-00000-of-00001")
            _file_delete("model.ckpt-1.meta")
            _file_delete("model.ckpt-1.index")
            _file_delete("model.ckpt-1.data-00000-of-00001")
            _file_delete(str(tests_path / "checkpoint"))
            _file_delete("input_v2_compat.json")
            _file_delete("lcurve.out")

    def test_finetune_standard(self) -> None:
        for i in range(len(self.INPUT_PRES)):
            self.valid_data = self.VALID_DATAS[i]
            pretrained_bias = get_tensor_by_name(
                self.PRE_MODELS[i], "fitting_attr/t_bias_atom_e"
            )
            finetuned_bias = get_tensor_by_name(
                self.FINETUNED_MODELS[i], "fitting_attr/t_bias_atom_e"
            )
            sorter = np.argsort(self.PRE_MAPS[i])
            idx_type_map = sorter[
                np.searchsorted(self.PRE_MAPS[i], self.FINETUNED_MAPS[i], sorter=sorter)
            ]
            test_data = self.valid_data.get_test()
            atom_nums = np.tile(np.bincount(test_data["type"][0])[idx_type_map], (4, 1))

            dp = DeepPotential(self.PRE_MODELS[i])
            energy = dp.eval(
                test_data["coord"], test_data["box"], test_data["type"][0]
            )[0]
            energy_diff = test_data["energy"] - energy
            finetune_shift = (
                finetuned_bias[idx_type_map] - pretrained_bias[idx_type_map]
            )
            ground_truth_shift = np.linalg.lstsq(atom_nums, energy_diff, rcond=None)[
                0
            ].reshape(-1)

            dp_finetuned = DeepPotential(self.FINETUNED_MODELS[i])
            energy_finetuned = dp_finetuned.eval(
                test_data["coord"], test_data["box"], test_data["type"][0]
            )[0]
            energy_diff_finetuned = test_data["energy"] - energy_finetuned
            finetune_results = np.linalg.lstsq(
                atom_nums, energy_diff_finetuned, rcond=None
            )[0].reshape(-1)

            # check values
            np.testing.assert_almost_equal(
                finetune_shift, ground_truth_shift, default_places
            )
            np.testing.assert_almost_equal(finetune_results, 0.0, default_places)

    def test_finetune_mixed_type(self) -> None:
        for i in range(len(self.INPUT_PRES)):
            self.valid_data = self.VALID_DATAS[i]
            pretrained_bias = get_tensor_by_name(
                self.PRE_MODELS[i], "fitting_attr/t_bias_atom_e"
            )
            finetuned_bias_mixed_type = get_tensor_by_name(
                self.FINETUNED_MODEL_MIXS[i], "fitting_attr/t_bias_atom_e"
            )
            sorter = np.argsort(self.PRE_MAPS[i])
            idx_type_map = sorter[
                np.searchsorted(self.PRE_MAPS[i], self.FINETUNED_MAPS[i], sorter=sorter)
            ]
            test_data = self.valid_data.get_test()
            atom_nums = np.tile(np.bincount(test_data["type"][0])[idx_type_map], (4, 1))

            dp = DeepPotential(self.PRE_MODELS[i])
            energy = dp.eval(
                test_data["coord"], test_data["box"], test_data["type"][0]
            )[0]
            energy_diff = test_data["energy"] - energy
            finetune_shift = (
                finetuned_bias_mixed_type[idx_type_map] - pretrained_bias[idx_type_map]
            )
            ground_truth_shift = np.linalg.lstsq(atom_nums, energy_diff, rcond=None)[
                0
            ].reshape(-1)

            dp_finetuned_mixed_type = DeepPotential(self.FINETUNED_MODEL_MIXS[i])
            energy_finetuned = dp_finetuned_mixed_type.eval(
                test_data["coord"], test_data["box"], test_data["type"][0]
            )[0]
            energy_diff_finetuned = test_data["energy"] - energy_finetuned
            finetune_results = np.linalg.lstsq(
                atom_nums, energy_diff_finetuned, rcond=None
            )[0].reshape(-1)

            # check values
            np.testing.assert_almost_equal(
                finetune_shift, ground_truth_shift, default_places
            )
            np.testing.assert_almost_equal(finetune_results, 0.0, default_places)


def test_finetune_input_script(tmp_path, monkeypatch):
    """Fine-tuning keeps the input selection and the pretrained type order."""
    monkeypatch.chdir(tmp_path)
    config = j_loader(str(tests_path / "finetune/input_pretrain.json"))
    for key in ("training_data", "validation_data"):
        config["training"][key]["systems"] = str(tests_path / "finetune/data")
    model = config["model"]
    types = model["type_map"]
    script = tmp_path / "input.json"
    script.write_text(json.dumps(config))
    run_dp("dp --tf train input.json")
    run_dp("dp --tf freeze -o pre.pb")
    model["descriptor"]["sel"] = 128
    model["descriptor"]["exclude_types"] = [[0, 1]]
    model["fitting_net"]["atom_ener"] = [-1.0, -0.5]
    model["type_map"] = ["O", "H"]
    script.write_text(json.dumps(config))
    run_dp(
        "dp --tf train input.json --finetune pre.pb --no-use-pretrain-script -o result.json"
    )
    result = json.loads((tmp_path / "result.json").read_text())["model"]
    assert result["descriptor"]["sel"] == 128
    assert result["descriptor"]["exclude_types"] == [[3, 0]]
    assert result["fitting_net"]["atom_ener"] == [-0.5, None, None, -1.0]
    assert result["type_map"] == types
    run_dp("dp --tf freeze -o tuned.pb")
    model["fitting_net"].pop("atom_ener")
    with pytest.raises(ValueError, match="Keep atom_ener"):
        replace_model_params_with_pretrained_model(
            {"model": model.copy()}, "tuned.pb", use_pretrain_script=False
        )
    tuned = DeepPotential("tuned.pb")
    for index, value in [(0, -0.5), (3, -1.0)]:
        energy, _, _ = tuned.eval(np.zeros((1, 3)), None, [index])
        np.testing.assert_allclose(energy, value, atol=1e-6)

    # A free bias must fit the retained O-H exclusion.
    system = tmp_path / "oh"
    frames = system / "set.000"
    frames.mkdir(parents=True)
    (system / "type.raw").write_text("0 1\n")
    (system / "type_map.raw").write_text("H O\n")
    coord = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    np.save(frames / "coord.npy", coord)
    np.save(frames / "force.npy", np.zeros_like(coord))
    np.save(frames / "box.npy", (30 * np.eye(3)).reshape(1, 9))
    np.save(frames / "energy.npy", np.array([9.0]))
    for key in ("training_data", "validation_data"):
        config["training"][key].update(systems=[str(system)], batch_size=1)
    config["training"]["numb_steps"] = 0
    model["fitting_net"]["atom_ener"] = [-1.0, None]
    script.write_text(json.dumps(config))
    run_dp("dp --tf train input.json --finetune pre.pb --no-use-pretrain-script")
    run_dp("dp --tf freeze -o partial.pb")
    partial = DeepPotential("partial.pb")
    energy, _, _ = partial.eval(coord, 30 * np.eye(3), [0, 3])
    np.testing.assert_allclose(energy, 9.0, atol=1e-6)
    hydrogen, _, _ = partial.eval(np.zeros((1, 3)), None, [0])
    np.testing.assert_allclose(hydrogen, 10.0, atol=1e-6)


def test_finetune_rejects_changed_descriptor_mean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = j_loader(str(tests_path / "finetune/input_pretrain.json"))
    for key in ("training_data", "validation_data"):
        config["training"][key]["systems"] = str(tests_path / "finetune/data")
    descriptor = config["model"]["descriptor"]
    descriptor["set_davg_zero"] = False
    (tmp_path / "input.json").write_text(json.dumps(config))
    run_dp("dp --tf train input.json")
    run_dp("dp --tf freeze -o pre.pb")
    assert np.any(get_tensor_by_name("pre.pb", "descrpt_attr/t_avg") != 0)
    config["model"]["fitting_net"]["atom_ener"] = [1.0, None, None, None]
    with pytest.raises(ValueError, match="atom_ener requires"):
        replace_model_params_with_pretrained_model(
            config, "pre.pb", use_pretrain_script=False
        )
    descriptor["set_davg_zero"] = True
    with np.testing.assert_raises_regex(ValueError, "set_davg_zero"):
        replace_model_params_with_pretrained_model(
            config, "pre.pb", use_pretrain_script=False
        )


@pytest.mark.parametrize(
    ("kind", "default"), [("se_atten", True), ("dpa1", True), ("se_atten_v2", False)]
)
def test_finetune_descriptor_default(monkeypatch, kind, default):
    from deepmd.tf.utils import (
        finetune,
    )

    model = {
        "type_map": ["H"],
        "descriptor": {"type": kind},
        "fitting_net": {"type": "ener"},
    }
    pretrained = {
        "model": {**model, "descriptor": {"type": kind, "set_davg_zero": default}}
    }
    monkeypatch.setattr(
        finetune, "get_tensor_by_name", lambda *_: json.dumps(pretrained)
    )
    finetune.replace_model_params_with_pretrained_model(
        {"model": model}, "pre.pb", use_pretrain_script=False
    )
    model["fitting_net"] = {"type": "ener", "atom_ener": [None]}
    pretrained["model"]["fitting_net"]["atom_ener"] = [1.0]
    finetune.replace_model_params_with_pretrained_model(
        {"model": model}, "pre.pb", use_pretrain_script=False
    )
    pretrained["model"]["descriptor"]["set_davg_zero"] = not default
    with pytest.raises(ValueError, match="set_davg_zero"):
        finetune.replace_model_params_with_pretrained_model(
            {"model": model}, "pre.pb", use_pretrain_script=False
        )


@pytest.mark.parametrize("inherited", [True, False])
@pytest.mark.parametrize("oxygen", [np.nan, 5.0])
def test_atomic_energy_assignment(inherited, oxygen, monkeypatch):
    from unittest.mock import (
        Mock,
    )

    from deepmd.tf.fit.ener import (
        change_energy_bias_lower,
    )

    info = Mock()
    monkeypatch.setattr("deepmd.tf.fit.ener.log.info", info)
    system = Mock(pbc=False)
    system.get_test.return_value = {
        "box": np.zeros((1, 9)),
        "coord": np.zeros((1, 9)),
        "type": np.array([[0, 0, 2]]),
        "energy": np.array([[13.0]]),
    }
    model = Mock()
    model.get_dim_fparam.return_value = model.get_dim_aparam.return_value = 0
    model.get_rcut.return_value = 6.0
    model.get_model_def_script.return_value = {
        "fitting_net": {"atom_ener": [None] * 3 if inherited else []}
    }
    model.eval.return_value = (np.array([[7.0 if inherited else 10.0]]),)
    bias = change_energy_bias_lower(
        Mock(data_systems=[system], mixed_type=False),
        model,
        ["O", "H"],
        ["H", "X", "O"],
        np.array([2.0, 8.0, 3.0]),
        assigned_bias=np.array([4.0, 6.0, oxygen]),
    )
    info.assert_any_call(
        "RMSE of atomic energy after linear regression is: 0.0 eV/atom."
    )
    assert model.eval.call_count == (1 if inherited else 2)
    np.testing.assert_allclose(bias, [4.0, 6.0, 5.0])
