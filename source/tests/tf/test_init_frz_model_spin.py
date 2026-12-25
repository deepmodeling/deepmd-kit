# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
import unittest

import numpy as np
import pytest

from deepmd.tf.env import (
    GLOBAL_NP_FLOAT_PRECISION,
    tf,
)
from deepmd.tf.train.run_options import (
    RunOptions,
)
from deepmd.tf.train.trainer import (
    DPTrainer,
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


def _init_models():
    data_file = str(tests_path / os.path.join("init_frz_model", "data"))
    frozen_model = str(tests_path / "init_frz_se_a_spin.pb")
    ckpt = str(tests_path / "init_frz_se_a_spin.ckpt")
    run_opt_ckpt = RunOptions(init_model=ckpt, log_level=20)
    run_opt_frz = RunOptions(init_frz_model=frozen_model, log_level=20)
    INPUT = str(tests_path / "input.json")
    jdata = j_loader("test_model_spin.json")

    jdata["training"]["save_ckpt"] = ckpt
    jdata["training"]["training_data"]["systems"] = [str(tests_path / "model_spin/")]
    jdata["training"]["validation_data"]["systems"] = [str(tests_path / "model_spin/")]

    with open(INPUT, "w") as fp:
        json.dump(jdata, fp, indent=4)
    ret = run_dp("dp train " + INPUT)
    np.testing.assert_equal(ret, 0, "DP train failed!")
    ret = run_dp("dp freeze -c " + str(tests_path) + " -o " + frozen_model)
    np.testing.assert_equal(ret, 0, "DP freeze failed!")
    jdata = update_deepmd_input(jdata, warning=True, dump="input_v2_compat.json")
    jdata = normalize(jdata)
    model_ckpt = DPTrainer(jdata, run_opt=run_opt_ckpt)

    jdata = j_loader("test_model_spin.json")
    jdata["training"]["save_ckpt"] = ckpt
    jdata["training"]["training_data"]["systems"] = [str(tests_path / "model_spin/")]
    jdata["training"]["validation_data"]["systems"] = [str(tests_path / "model_spin/")]
    jdata["loss"]["type"] = "ener_spin"
    jdata = update_deepmd_input(jdata, warning=True, dump="input_v2_compat.json")
    jdata = normalize(jdata)
    model_frz = DPTrainer(jdata, run_opt=run_opt_frz)

    rcut = model_ckpt.model.get_rcut()
    type_map = model_ckpt.model.get_type_map()
    data = DeepmdDataSystem(
        systems=jdata["training"]["training_data"]["systems"],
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
        },
        "force": {
            "ndof": 3,
            "atomic": True,
            "must": False,
            "high_prec": False,
            "type_sel": None,
            "repeat": 1,
            "default": 0.0,
        },
        "virial": {
            "ndof": 9,
            "atomic": False,
            "must": False,
            "high_prec": False,
            "type_sel": None,
            "repeat": 1,
            "default": 0.0,
        },
        "atom_ener": {
            "ndof": 1,
            "atomic": True,
            "must": False,
            "high_prec": False,
            "type_sel": None,
            "repeat": 1,
            "default": 0.0,
        },
        "atom_pref": {
            "ndof": 1,
            "atomic": True,
            "must": False,
            "high_prec": False,
            "type_sel": None,
            "repeat": 3,
            "default": 0.0,
        },
    }
    data.add_dict(data_requirement)
    stop_batch = jdata["training"]["numb_steps"]

    return INPUT, ckpt, frozen_model, model_ckpt, model_frz, data, stop_batch


class TestInitFrzModelR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        (
            cls.INPUT,
            cls.CKPT,
            cls.FROZEN_MODEL,
            CKPT_TRAINER,
            FRZ_TRAINER,
            VALID_DATA,
            STOP_BATCH,
        ) = _init_models()

        cls.dp_ckpt = CKPT_TRAINER
        cls.dp_frz = FRZ_TRAINER
        cls.valid_data = VALID_DATA
        cls.stop_batch = STOP_BATCH

    @classmethod
    def tearDownClass(cls) -> None:
        _file_delete(cls.INPUT)
        _file_delete(cls.FROZEN_MODEL)
        _file_delete("out.json")
        _file_delete(str(tests_path / "checkpoint"))
        _file_delete(cls.CKPT + ".meta")
        _file_delete(cls.CKPT + ".index")
        _file_delete(cls.CKPT + ".data-00000-of-00001")
        _file_delete(cls.CKPT + "-0.meta")
        _file_delete(cls.CKPT + "-0.index")
        _file_delete(cls.CKPT + "-0.data-00000-of-00001")
        _file_delete(cls.CKPT + "-1.meta")
        _file_delete(cls.CKPT + "-1.index")
        _file_delete(cls.CKPT + "-1.data-00000-of-00001")
        _file_delete("input_v2_compat.json")
        _file_delete("lcurve.out")

    def test_single_frame(self) -> None:
        valid_batch = self.valid_data.get_batch()
        natoms = valid_batch["natoms_vec"]
        tf.reset_default_graph()
        self.dp_ckpt.build(self.valid_data, self.stop_batch)
        self.dp_ckpt._init_session()
        feed_dict_ckpt = self.dp_ckpt.get_feed_dict(valid_batch, is_training=False)
        ckpt_rmse_ckpt = self.dp_ckpt.loss.eval(
            self.dp_ckpt.sess, feed_dict_ckpt, natoms
        )
        tf.reset_default_graph()

        self.dp_frz.build(self.valid_data, self.stop_batch)
        self.dp_frz._init_session()
        feed_dict_frz = self.dp_frz.get_feed_dict(valid_batch, is_training=False)
        ckpt_rmse_frz = self.dp_frz.loss.eval(self.dp_frz.sess, feed_dict_frz, natoms)
        tf.reset_default_graph()

        # check values
        np.testing.assert_almost_equal(
            ckpt_rmse_ckpt["rmse_e"], ckpt_rmse_frz["rmse_e"], default_places
        )
        np.testing.assert_almost_equal(
            ckpt_rmse_ckpt["rmse_fr"], ckpt_rmse_frz["rmse_fr"], default_places
        )
        np.testing.assert_almost_equal(
            ckpt_rmse_ckpt["rmse_fm"], ckpt_rmse_frz["rmse_fm"], default_places
        )
        np.testing.assert_almost_equal(
            ckpt_rmse_ckpt["rmse_v"], ckpt_rmse_frz["rmse_v"], default_places
        )


@pytest.mark.parametrize("mixed", [False, True])
def test_spin_validation_without_magnetic_atoms(tmp_path, monkeypatch, mixed):
    """Validation can omit every magnetic and virtual atom type."""
    monkeypatch.chdir(tmp_path)
    system = tests_path / "model_spin"
    types = np.loadtxt(system / "type.raw", dtype=int)
    keep = types == 1
    validation = tmp_path / "validation"
    data = validation / "set.000"
    data.mkdir(parents=True)
    np.savetxt(validation / "type.raw", types[keep], fmt="%d")
    for key in ("box", "coord", "energy", "force"):
        array = np.load(system / "set.000" / f"{key}.npy")[:1]
        if key in ("coord", "force"):
            array = array.reshape(1, -1, 3)[:, keep].reshape(1, -1)
        np.save(data / f"{key}.npy", array)
    config = j_loader(str(tests_path / "test_model_spin.json"))
    training = config["training"]
    training["training_data"]["systems"] = [str(system if mixed else validation)]
    training["validation_data"]["systems"] = [str(validation)]
    if mixed:
        # Include the training frame as the only magnetic validation reference.
        validate = DPTrainer.valid_on_the_fly

        def validate_mixed(self, fp, train_batches, valid_batches, **kwargs):
            validate(self, fp, train_batches, valid_batches + train_batches, **kwargs)

        monkeypatch.setattr(DPTrainer, "valid_on_the_fly", validate_mixed)
    training.update(numb_steps=1, disp_freq=1)
    config["loss"]["type"] = "ener_spin"
    (tmp_path / "input.json").write_text(json.dumps(config))
    run_dp("dp --tf train input.json")
    curve = np.genfromtxt("lcurve.out", names=True, ndmin=1)
    for key in ("rmse_val", "rmse_trn"):
        assert np.isfinite(curve[key]).all()
    if mixed:
        assert np.isfinite(curve["rmse_fm_trn"]).all()
        np.testing.assert_array_equal(curve["rmse_fm_val"], curve["rmse_fm_trn"])
    else:
        assert np.isnan(curve["rmse_fm_val"]).all()
        assert np.isnan(curve["rmse_fm_trn"]).all()


@pytest.mark.parametrize("virtual", [0, 1])
def test_magnetic_force_summary(virtual):
    from deepmd.tf.loss.ener import (
        EnerSpinLoss,
    )

    with tf.Graph().as_default(), tf.Session() as session:
        count = 1 + virtual
        loss = EnerSpinLoss(starter_learning_rate=1.0, use_spin=[True])
        outputs = {
            key: tf.zeros([1, width], dtype=GLOBAL_NP_FLOAT_PRECISION)
            for key, width in (
                ("energy", 1),
                ("force", 3 * count),
                ("virial", 9),
                ("atom_ener", count),
            )
        }
        labels = {
            **outputs,
            "atom_pref": outputs["force"],
            **{f"find_{key}": 1.0 for key in outputs},
        }
        objective, _ = loss.build(
            1.0, tf.constant([count, count, 1, virtual]), outputs, labels, "train"
        )
        value, summary = session.run([objective, loss.l2_loss_force_m_summary])
        assert value == 0
        rmse = tf.Summary.FromString(summary).value[0].simple_value
        if virtual:
            assert rmse == 0
        else:
            assert np.isnan(rmse)
