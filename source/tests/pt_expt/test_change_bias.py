# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import shutil
import tempfile
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.loss import (
    EnergyLoss,
)
from deepmd.dpmodel.stats.samples import (
    make_stat_input,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.main import (
    main,
)
from deepmd.pt_expt.entrypoints.main import (
    _update_changed_model_tensors,
    get_trainer,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train.multi_task import (
    preprocess_shared_params,
)
from deepmd.pt_expt.train.training import (
    model_change_out_bias,
)
from deepmd.utils.argcheck import (
    normalize,
)


def to_numpy(x):
    """Convert array-like (numpy or torch.Tensor) to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


EXAMPLE_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "examples",
    "water",
)


def run_dp(cmd: str) -> int:
    """Run DP directly from the entry point."""
    cmds = cmd.split()
    if cmds[0] == "dp":
        cmds = cmds[1:]
    else:
        raise RuntimeError("The command is not dp")
    main(cmds)
    return 0


def _make_config(data_dir: str) -> dict:
    """Build a minimal config dict for change-bias tests."""
    return {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [6, 12],
                "rcut_smth": 0.50,
                "rcut": 3.00,
                "neuron": [8, 16],
                "resnet_dt": False,
                "axis_neuron": 4,
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [16, 16],
                "resnet_dt": True,
                "seed": 1,
            },
            "data_stat_nbatch": 1,
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_f": 1000,
            "limit_pref_f": 1,
            "start_pref_v": 0,
            "limit_pref_v": 0,
        },
        "training": {
            "training_data": {
                "systems": [os.path.join(data_dir, "data_0")],
                "batch_size": 1,
            },
            "validation_data": {
                "systems": [os.path.join(data_dir, "data_0")],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": 1,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": 1,
        },
    }


def _make_multitask_config(data_dir: str) -> dict:
    """Split the single-task config into two branches that share its descriptor."""
    config = _make_config(data_dir)
    model = config.pop("model")
    loss = config.pop("loss")
    training = config["training"]
    data = {key: training.pop(key) for key in ("training_data", "validation_data")}
    branches = ("model_1", "model_2")
    config["model"] = {
        "shared_dict": {
            "type_map": model["type_map"],
            "descriptor": model["descriptor"],
        },
        "model_dict": {
            branch: {
                "type_map": "type_map",
                "descriptor": "descriptor",
                "fitting_net": deepcopy(model["fitting_net"]),
                "data_stat_nbatch": 1,
            }
            for branch in branches
        },
    }
    config["loss_dict"] = {branch: deepcopy(loss) for branch in branches}
    training["model_prob"] = dict.fromkeys(branches, 1.0)
    training["data_dict"] = {branch: deepcopy(data) for branch in branches}
    return config


def _make_subset_dataset(src_system: str, dst_system: str, n_frames: int) -> None:
    """Copy ``type{,_map}.raw`` and the first ``n_frames`` of every ``.npy``
    in ``set.000`` from ``src_system`` to ``dst_system``.

    Limiting the number of frames bounds the memory used by the statistics tests.
    """
    src_set = os.path.join(src_system, "set.000")
    dst_set = os.path.join(dst_system, "set.000")
    os.makedirs(dst_set, exist_ok=True)
    for raw in ("type.raw", "type_map.raw"):
        src = os.path.join(src_system, raw)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(dst_system, raw))
    for fname in os.listdir(src_set):
        if not fname.endswith(".npy"):
            continue
        arr = np.load(os.path.join(src_set, fname))
        np.save(os.path.join(dst_set, fname), arr[:n_frames])


class TestChangeBias(unittest.TestCase):
    """Test dp change-bias for the pt_expt backend."""

    @classmethod
    def setUpClass(cls) -> None:
        full_data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(full_data_dir):
            raise unittest.SkipTest(f"Example data not found: {full_data_dir}")
        cls.tmpdir = tempfile.mkdtemp()
        cls.old_cwd = os.getcwd()

        # Bound peak memory while still fitting all frames of the subset.
        data_dir = os.path.join(cls.tmpdir, "data")
        os.makedirs(data_dir, exist_ok=True)
        _make_subset_dataset(
            src_system=os.path.join(full_data_dir, "data_0"),
            dst_system=os.path.join(data_dir, "data_0"),
            n_frames=5,
        )
        cls.data_dir = data_dir
        cls.data_file = [os.path.join(data_dir, "data_0")]

        os.chdir(cls.tmpdir)

        # Build & train 1-step model
        config = _make_config(data_dir)
        config["model"]["preset_out_bias"] = {"energy": [-10.0, -13.6]}
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        config["training"]["save_ckpt"] = "model.ckpt"
        cls.config = config
        trainer = get_trainer(deepcopy(config))
        trainer.run()

        cls.model_path = os.path.join(cls.tmpdir, "model.ckpt.pt")

        # A checkpoint may already carry a downstream-adjusted finite bias.
        model = trainer.wrapper.model["Default"]
        old_bias = model.get_out_bias()
        model.set_out_bias(
            torch.as_tensor(
                [7.0, 8.0], dtype=old_bias.dtype, device=old_bias.device
            ).reshape(old_bias.shape)
        )
        checkpoint = torch.load(cls.model_path, map_location=DEVICE, weights_only=True)
        checkpoint["model"] = trainer.wrapper.state_dict()
        torch.save(checkpoint, cls.model_path)
        cls.original_bias = to_numpy(model.get_out_bias()).copy()

    @classmethod
    def tearDownClass(cls) -> None:
        os.chdir(cls.old_cwd)
        shutil.rmtree(cls.tmpdir)

    def _load_model_from_ckpt(self, ckpt_path: str):
        """Load a pt_expt model from a .pt checkpoint."""
        import torch

        state_dict = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        model_state = state_dict["model"]
        model_params = model_state["_extra_state"]["model_params"]
        model = get_model(model_params)
        wrapper = ModelState(model)
        wrapper.load_state_dict(model_state)
        return model

    def _expected_fitted_bias(self):
        model = self._load_model_from_ckpt(self.model_path)
        # Compare against the established no-preset statistics path with the
        # same network and adjusted bias, rather than starting from the preset.
        model.atomic_model.preset_out_bias = None
        data = DeepmdDataSystem(
            systems=self.data_file,
            batch_size=1,
            test_size=1,
            rcut=model.get_rcut(),
            type_map=model.get_type_map(),
        )
        data.add_data_requirements(
            EnergyLoss(starter_learning_rate=1.0).label_requirement
        )
        sampled = make_stat_input(data, min(data.get_nbatches()))
        return to_numpy(model_change_out_bias(model, sampled).get_out_bias())

    def _assert_preset_bias_update(self, model) -> None:
        np.testing.assert_allclose(
            to_numpy(model.get_out_bias()), self._expected_fitted_bias(), atol=1e-10
        )
        self.assertEqual(
            model.atomic_model.preset_out_bias, {"energy": [[-10.0], [-13.6]]}
        )

    def test_default_bias_helper_preserves_preset_behavior(self) -> None:
        model = self._load_model_from_ckpt(self.model_path)
        np.testing.assert_allclose(to_numpy(model.get_out_bias()), self.original_bias)
        sampled = [{"atype": np.array([[0, 1]], dtype=np.int32)}]
        model_change_out_bias(model, sampled)
        np.testing.assert_allclose(
            to_numpy(model.get_out_bias()).reshape(-1), [-10.0, -13.6]
        )

    def test_change_bias_with_data(self) -> None:
        output_path = os.path.join(self.tmpdir, "model_data_bias.pt")
        run_dp(
            f"dp --pt-expt change-bias {self.model_path} "
            f"-s {self.data_file[0]} -o {output_path}"
        )
        updated_model = self._load_model_from_ckpt(output_path)
        updated_bias = to_numpy(updated_model.get_out_bias())
        self._assert_preset_bias_update(updated_model)
        original_bias = np.array(self.original_bias)
        # Bias should have changed from the original
        self.assertFalse(
            np.allclose(original_bias, updated_bias),
            "Bias should have changed after change-bias with data",
        )

    def test_set_bias_uses_all_copies_per_system(self) -> None:
        """Each single-atom system fits its own copy-weighted mean energy."""
        root = Path(self.tmpdir) / "weighted"
        for atype, copies in enumerate(([2, 1], [4, 1])):
            system = root / str(atype)
            folder = system / "set.000"
            folder.mkdir(parents=True)
            (system / "type.raw").write_text(f"{atype}\n")
            (system / "type_map.raw").write_text("O H\n")
            (system / "nopbc").touch()
            np.save(folder / "coord.npy", np.zeros((2, 3)))
            np.save(folder / "energy.npy", [0.0, 3.0])
            np.save(folder / "numb_copy.npy", copies)

        output = Path(self.tmpdir) / "weighted.pt"
        run_dp(
            f"dp --pt-expt change-bias {self.model_path} "
            f"-m set -n 0 -s {root} -o {output}"
        )
        model = self._load_model_from_ckpt(str(output))
        np.testing.assert_allclose(to_numpy(model.get_out_bias()).ravel(), [1.0, 0.6])

    def test_change_bias_with_data_sys_file(self) -> None:
        tmp_file = tempfile.NamedTemporaryFile(
            delete=False, suffix=".txt", dir=self.tmpdir
        )
        with open(tmp_file.name, "w") as f:
            f.writelines([sys + "\n" for sys in self.data_file])

        output_path = os.path.join(self.tmpdir, "model_file_bias.pt")
        run_dp(
            f"dp --pt-expt change-bias {self.model_path} "
            f"-f {tmp_file.name} -o {output_path}"
        )
        updated_model = self._load_model_from_ckpt(output_path)
        updated_bias = to_numpy(updated_model.get_out_bias())
        original_bias = np.array(self.original_bias)
        # Bias should have changed from the original
        self.assertFalse(
            np.allclose(original_bias, updated_bias),
            "Bias should have changed after change-bias with data file",
        )

    def test_change_bias_with_user_defined(self) -> None:
        user_bias = [0.1, 3.2]
        output_path = os.path.join(self.tmpdir, "model_user_bias.pt")
        run_dp(
            f"dp --pt-expt change-bias {self.model_path} "
            f"-b {' '.join(str(v) for v in user_bias)} -o {output_path}"
        )
        updated_model = self._load_model_from_ckpt(output_path)
        updated_bias = to_numpy(updated_model.get_out_bias())
        expected_bias = np.array(user_bias).reshape(updated_bias.shape)
        np.testing.assert_allclose(updated_bias, expected_bias)

        coords = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
        types = [0, 1, 1]
        energies = []
        for checkpoint in (self.model_path, output_path):
            frozen = checkpoint + ".pte"
            run_dp(f"dp --pt-expt freeze -c {checkpoint} -o {frozen}")
            energy, _, _ = DeepPot(frozen).eval(coords, None, types)
            energies.append(energy)
        shift = (expected_bias - self.original_bias).ravel()[types].sum()
        np.testing.assert_allclose(energies[1] - energies[0], shift, atol=1e-6)

    def test_change_bias_rejects_frozen_output(self) -> None:
        for suffix in (".pte", ".pt2"):
            with self.subTest(suffix=suffix):
                output = Path(self.tmpdir) / ("existing" + suffix)
                output.write_bytes(b"existing deployment")
                with self.assertRaisesRegex(ValueError, "dp --pt-expt freeze"):
                    main(
                        [
                            "--pt-expt",
                            "change-bias",
                            self.model_path,
                            "-b",
                            "0.1",
                            "3.2",
                            "-o",
                            str(output),
                        ]
                    )
                self.assertEqual(output.read_bytes(), b"existing deployment")

    def test_change_bias_preserves_checkpoint_storage_aliases(self) -> None:
        alias_path = os.path.join(self.tmpdir, "model_alias.pt")
        output_path = os.path.join(self.tmpdir, "model_alias_user_bias.pt")
        state_dict = torch.load(self.model_path, map_location=DEVICE, weights_only=True)
        model_state = state_dict["model"]
        key = "model.Default.atomic_model.descriptor.davg"
        peer_key = "model.Default.atomic_model.descriptor.dstd"
        self.assertIn(key, model_state)
        self.assertIn(peer_key, model_state)
        model_state[peer_key] = model_state[key]
        torch.save(state_dict, alias_path)

        user_bias = [0.1, 3.2]
        run_dp(
            f"dp --pt-expt change-bias {alias_path} "
            f"-b {' '.join(str(v) for v in user_bias)} -o {output_path}"
        )
        updated_state = torch.load(output_path, map_location=DEVICE, weights_only=True)[
            "model"
        ]
        self.assertEqual(
            updated_state[key].untyped_storage().data_ptr(),
            updated_state[peer_key].untyped_storage().data_ptr(),
        )
        updated_bias = updated_state["model.Default.atomic_model.out_bias"]
        expected_bias = torch.as_tensor(
            user_bias, dtype=updated_bias.dtype, device=updated_bias.device
        ).view(updated_bias.shape)
        torch.testing.assert_close(updated_bias, expected_bias)


@pytest.mark.parametrize("suffix", [".pte", ".pt2"])
@pytest.mark.parametrize("output_suffix", [".pt", ".pte", ".pt2"])
@pytest.mark.parametrize("exists", [False, True])
def test_change_bias_rejects_frozen_input(tmp_path, suffix, output_suffix, exists):
    frozen = tmp_path / f"input{suffix}"
    frozen.write_bytes(b"invalid archive")
    output = tmp_path / f"output{output_suffix}"
    if exists:
        output.write_bytes(b"existing content")
    with pytest.raises(
        ValueError, match=r"original \.pt checkpoint.*dp --pt-expt freeze"
    ):
        main(
            [
                "--pt-expt",
                "change-bias",
                str(frozen),
                "-f",
                str(tmp_path / "missing-data"),
                "-o",
                str(output),
            ]
        )
    if exists:
        assert output.read_bytes() == b"existing content"
    else:
        assert not output.exists()


class TestChangeBiasFittingStats(unittest.TestCase):
    """Test that model_change_out_bias recomputes fitting stats for set-by-statistic."""

    def _make_mock_model(self):
        from unittest.mock import (
            MagicMock,
        )

        from deepmd.dpmodel.model.dp_model import (
            DPModelCommon,
        )

        fitting_net = MagicMock()

        class FakeModel(DPModelCommon):
            atomic_model = MagicMock(**{"has_long_range.return_value": False})

            def get_out_bias(self):
                return np.array([[0.0, 0.0]])

            def get_type_map(self):
                return ["O", "H"]

            def get_fitting_net(self):
                return fitting_net

            def change_out_bias(self, *args, **kwargs):
                pass

        return FakeModel(), fitting_net

    def test_compute_input_stats_called(self) -> None:
        from deepmd.pt_expt.train.training import (
            model_change_out_bias,
        )

        model, fitting_net = self._make_mock_model()
        sample_func = [{"energy": np.zeros((1, 1))}]

        model_change_out_bias(model, sample_func, _bias_adjust_mode="set-by-statistic")

        fitting_net.compute_input_stats.assert_called_once_with(sample_func)

    def test_compute_input_stats_not_called_for_change(self) -> None:
        from deepmd.pt_expt.train.training import (
            model_change_out_bias,
        )

        model, fitting_net = self._make_mock_model()
        sample_func = [{"energy": np.zeros((1, 1))}]

        model_change_out_bias(
            model, sample_func, _bias_adjust_mode="change-by-statistic"
        )

        fitting_net.compute_input_stats.assert_not_called()


class TestChangeBiasMultiTask(unittest.TestCase):
    """Test dp change-bias on one branch of a multi-task checkpoint."""

    @classmethod
    def setUpClass(cls) -> None:
        full_data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(full_data_dir):
            raise unittest.SkipTest(f"Example data not found: {full_data_dir}")
        cls.tmpdir = tempfile.mkdtemp()
        cls.old_cwd = os.getcwd()
        data_dir = os.path.join(cls.tmpdir, "data")
        _make_subset_dataset(
            src_system=os.path.join(full_data_dir, "data_0"),
            dst_system=os.path.join(data_dir, "data_0"),
            n_frames=5,
        )
        cls.data_file = os.path.join(data_dir, "data_0")
        os.chdir(cls.tmpdir)

        config = _make_multitask_config(data_dir)
        config["model"], shared_links = preprocess_shared_params(config["model"])
        config = update_deepmd_input(config, warning=False)
        config = normalize(config, multi_task=True)
        config["training"]["save_ckpt"] = "model.ckpt"
        get_trainer(deepcopy(config), shared_links=shared_links).run()
        cls.model_path = os.path.join(cls.tmpdir, "model.ckpt.pt")
        cls.state = cls._load_state(cls.model_path)

    @classmethod
    def tearDownClass(cls) -> None:
        os.chdir(cls.old_cwd)
        shutil.rmtree(cls.tmpdir)

    @staticmethod
    def _load_state(path: str) -> dict:
        return torch.load(path, map_location=DEVICE, weights_only=True)["model"]

    @staticmethod
    def _shared_storage(state: dict) -> list[list[str]]:
        """The groups of tensors of a state that share their storage."""
        groups: dict[int, list[str]] = {}
        for key, value in state.items():
            if torch.is_tensor(value):
                groups.setdefault(value.untyped_storage().data_ptr(), []).append(key)
        return sorted(sorted(keys) for keys in groups.values() if len(keys) > 1)

    def _changed(self, output_path: str) -> dict[str, torch.Tensor]:
        """The tensors that a changed checkpoint does not share with the input."""
        updated = self._load_state(output_path)
        self.assertEqual(set(updated), set(self.state))
        self.assertEqual(updated["_extra_state"], self.state["_extra_state"])
        # The branches keep the tensors they share.
        shared = self._shared_storage(self.state)
        self.assertTrue(shared)
        self.assertEqual(self._shared_storage(updated), shared)
        return {
            key: value
            for key, value in updated.items()
            if key != "_extra_state" and not torch.equal(value, self.state[key])
        }

    def test_user_defined_bias_changes_one_branch(self) -> None:
        output_path = os.path.join(self.tmpdir, "model_user_bias.pt")
        user_bias = [0.1, 3.2]
        run_dp(
            f"dp --pt-expt change-bias {self.model_path} --task model_1 "
            f"-b {' '.join(str(v) for v in user_bias)} -o {output_path}"
        )
        changed = self._changed(output_path)
        self.assertEqual(list(changed), ["model.model_1.atomic_model.out_bias"])
        np.testing.assert_allclose(
            to_numpy(changed["model.model_1.atomic_model.out_bias"]).reshape(-1),
            user_bias,
        )

    def test_data_changes_one_branch(self) -> None:
        output_path = os.path.join(self.tmpdir, "model_data_bias.pt")
        # ``--model-branch`` and ``--head`` are aliases of ``--task``.
        run_dp(
            f"dp --pt-expt change-bias {self.model_path} --model-branch model_2 "
            f"-s {self.data_file} -o {output_path}"
        )
        changed = self._changed(output_path)
        self.assertIn("model.model_2.atomic_model.out_bias", changed)
        for key in changed:
            self.assertTrue(key.startswith("model.model_2.atomic_model.out_"), key)

    def test_branch_is_required(self) -> None:
        output_path = os.path.join(self.tmpdir, "model_refused.pt")
        for branch in ("", "--head model_3 "):
            with self.assertRaisesRegex(ValueError, "--task"):
                run_dp(
                    f"dp --pt-expt change-bias {self.model_path} {branch}"
                    f"-b 0.1 3.2 -o {output_path}"
                )


@unittest.skipUnless(torch.cuda.is_available(), "a second device is needed")
class TestChangeBiasAcrossDevices(unittest.TestCase):
    def test_changed_tensors_reach_a_checkpoint_on_another_device(self) -> None:
        """A model may hold tensors on another device than its checkpoint."""
        checkpoint = {
            "bias": torch.zeros(2, device="cuda"),
            "flag": torch.ones(1, device="cuda"),
        }
        bias = checkpoint["bias"]
        _update_changed_model_tensors(
            checkpoint, {"bias": torch.tensor([1.0, 2.0]), "flag": torch.ones(1)}
        )
        # The changed tensor is updated in place, on the device of the checkpoint.
        self.assertIs(checkpoint["bias"], bias)
        torch.testing.assert_close(bias.cpu(), torch.tensor([1.0, 2.0]))
        self.assertEqual(checkpoint["flag"].device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
