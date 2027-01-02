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

from deepmd import (
    checkpoint,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.infer import (
    open_session,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.prepare.bias import (
    change_model_out_bias,
    change_model_out_bias_by_task,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from deepmd.train.weights.change_bias import (
    change_bias,
)
from tests.cases.compositions.long_range import _config as long_range_model
from tests.cases.data.paths import (
    EXAMPLES,
)
from tests.cases.model_inputs.dpa4 import (
    expert_tasks,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.lmdb import (
    training_array,
    training_frame,
    write_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)
from tests.support.training.experts import (
    save_checkpoint,
)

_WATER = EXAMPLES / "datasets" / "water" / "tiny"


def _water_config() -> dict:
    """Fit a small SE-A model to two periodic frames of water."""
    config = _make_config(str(_WATER), numb_steps=1, model=se_a_water_model())
    config["training"].pop("validation_data")
    return config


def _water_frames(system: Path = _WATER, **conditions: np.ndarray) -> AtomicFrames:
    data = system / "set.000"
    types = np.loadtxt(system / "type.raw", dtype=int)
    return AtomicFrames(
        np.load(data / "coord.npy").reshape(-1, len(types), 3),
        types,
        pbc=True,
        cell=np.load(data / "box.npy").reshape(-1, 3, 3),
        conditions=conditions,
    )


def _train(config: dict, directory: str) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(directory)
        Trainer(*resolve_training(config)).run()


def _load_model(path: str) -> torch.nn.Module:
    return checkpoint.read(path).restore()


class TestChangeBias(unittest.TestCase):
    """Verify output corrections from ``dp change-bias``."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmpdir)
        config = _water_config()
        config["model"]["preset_out_bias"] = {"energy": [-10.0, -13.6]}
        _train(config, cls.tmpdir)
        cls.model_path = os.path.join(cls.tmpdir, "model.ckpt.pt")

        # A checkpoint may already carry a downstream-adjusted finite bias.
        payload = torch.load(cls.model_path, map_location="cpu", weights_only=True)
        bias = payload["model"]["model.Default.atomic_model.out_bias"]
        cls.original_bias = np.array([7.0, 8.0]).reshape(bias.shape)
        bias.copy_(torch.as_tensor(cls.original_bias))
        torch.save(payload, cls.model_path)

    def test_default_bias_helper_preserves_preset_behavior(self) -> None:
        model = _load_model(self.model_path)
        np.testing.assert_allclose(
            to_numpy_array(model.get_out_bias()), self.original_bias
        )
        sampled = [{"atype": np.array([[0, 1]], dtype=np.int32)}]
        change_model_out_bias(model, sampled)
        np.testing.assert_allclose(
            to_numpy_array(model.get_out_bias()).reshape(-1), [-10.0, -13.6]
        )

    def test_change_bias_with_data(self) -> None:
        """Refit the stored offsets to the energy residuals of both frames."""
        data = _WATER
        frames = _water_frames()
        labels = np.load(data / "set.000" / "energy.npy").reshape(-1)
        with open_session(self.model_path) as session:
            energies = session.predict(frames, outputs=("energy",))["energy"]
        counts = np.tile(np.bincount(frames.atom_types), (len(labels), 1))
        shift, *_ = np.linalg.lstsq(counts, labels - energies, rcond=None)
        expected = self.original_bias + shift.reshape(self.original_bias.shape)
        self.assertFalse(np.allclose(expected, self.original_bias))

        systems = Path(self.tmpdir) / "systems.txt"
        systems.write_text(f"{data}\n")
        for option, path in (("-s", data), ("-f", systems)):
            output = os.path.join(self.tmpdir, f"bias{option}.pt")
            main(["change-bias", self.model_path, option, str(path), "-o", output])
            model = _load_model(output)
            np.testing.assert_allclose(
                to_numpy_array(model.get_out_bias()), expected, rtol=1e-10, atol=1e-10
            )
            self.assertEqual(
                model.atomic_model.preset_out_bias, {"energy": [[-10.0], [-13.6]]}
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
        args = ["change-bias", self.model_path, "-m", "set", "-n", "0"]
        main([*args, "-s", str(root), "-o", str(output)])
        model = _load_model(str(output))
        np.testing.assert_allclose(
            to_numpy_array(model.get_out_bias()).ravel(), [1.0, 0.6]
        )

    def test_partial_atomic_reference_keeps_frame_equations(self) -> None:
        root = Path(self.tmpdir) / "partial"
        for i, energy in enumerate((2.0, 4.0)):
            values = {
                "coord": np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]),
                "box": np.eye(3).reshape(1, 9) * 8,
                "energy": np.array([energy]),
            }
            if i == 0:
                values["atom_ener"] = np.array([[10.0, 20.0]])
            write_system(root / str(i), np.array([0, 1]), [values], type_map=["O", "H"])
        output = Path(self.tmpdir) / "partial.pt"
        args = ["change-bias", self.model_path, "-m", "set", "-n", "0"]
        main([*args, "-s", str(root), "-o", str(output)])
        bias = _load_model(str(output)).get_out_bias()
        np.testing.assert_allclose(to_numpy_array(bias).ravel(), [1.5, 1.5])

    def test_set_bias_across_npy_and_lmdb(self) -> None:
        """O and OH observations determine the two offsets together."""
        root = Path(self.tmpdir) / "mixed"
        oxygen = {
            "coord": np.zeros((1, 3)),
            "box": np.eye(3).reshape(1, 9) * 8,
            "energy": np.array([2.0]),
        }
        write_system(root / "oxygen", np.array([0]), [oxygen], type_map=["O", "H"])
        frames = [training_frame(2, i) for i in range(2)]
        for frame, energy in zip(frames, [0.0, 8.0], strict=True):
            frame["energies"] = training_array(np.array(energy))
        write_lmdb(
            root / "oh.lmdb",
            {"nframes": 2, "type_map": ["O", "H"], "frame_idx_fmt": "012d"},
            frames,
        )
        for limit, hydrogen in ((0, 2.0), (1, -2.0)):
            output = Path(self.tmpdir) / f"mixed-{limit}.pt"
            args = ["change-bias", self.model_path, "-m", "set", "-s", str(root)]
            main([*args, "-n", str(limit), "-o", str(output)])
            bias = _load_model(str(output)).get_out_bias()
            np.testing.assert_allclose(to_numpy_array(bias).ravel(), [2.0, hydrogen])

    def test_change_bias_with_user_defined(self) -> None:
        user_bias = [0.1, 3.2]
        output_path = os.path.join(self.tmpdir, "model_user_bias.pt")
        main(
            [
                "change-bias",
                self.model_path,
                "-b",
                *map(str, user_bias),
                "-o",
                output_path,
            ]
        )
        previous = Path(output_path).read_bytes()
        for value in ("nan", "inf", "1e999"):
            with self.assertRaisesRegex(ValueError, "finite energy biases"):
                main(
                    [
                        "change-bias",
                        self.model_path,
                        "-b",
                        value,
                        "0",
                        "-o",
                        output_path,
                    ]
                )
            self.assertEqual(Path(output_path).read_bytes(), previous)
        updated_model = _load_model(output_path)
        updated_bias = to_numpy_array(updated_model.get_out_bias())
        expected_bias = np.array(user_bias).reshape(updated_bias.shape)
        np.testing.assert_allclose(updated_bias, expected_bias)

        frames = _water_frames()
        outputs = ("energy", "force", "virial")
        with (
            open_session(self.model_path) as source,
            open_session(output_path) as edited,
        ):
            initial = source.predict(frames, outputs=outputs)
            adjusted = edited.predict(frames, outputs=outputs)
        shift = (expected_bias - self.original_bias).ravel()[frames.atom_types].sum()
        np.testing.assert_allclose(
            adjusted["energy"], initial["energy"] + shift, rtol=1e-12, atol=1e-10
        )
        for name in ("force", "virial"):
            np.testing.assert_allclose(
                adjusted[name], initial[name], rtol=1e-12, atol=1e-10
            )

    def test_change_bias_rejects_frozen_output(self) -> None:
        for suffix in (".pte", ".pt2", ".dp", ".yaml"):
            with self.subTest(suffix=suffix):
                output = Path(self.tmpdir) / ("existing" + suffix)
                output.write_bytes(b"existing deployment")
                with self.assertRaisesRegex(ValueError, "dp freeze"):
                    main(
                        [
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

    def test_change_bias_preserves_model_aliases_without_progress(self) -> None:
        alias_path = os.path.join(self.tmpdir, "model_alias.pt")
        output_path = os.path.join(self.tmpdir, "model_alias_user_bias.pt")
        state_dict = torch.load(
            self.model_path, map_location=default_device(), weights_only=True
        )
        model_state = state_dict["model"]
        key = "model.Default.atomic_model.descriptor.davg"
        peer_key = "model.Default.atomic_model.descriptor.dstd"
        self.assertIn(key, model_state)
        self.assertIn(peer_key, model_state)
        # The archived precision can exceed the runtime descriptor precision.
        model_state["_extra_state"]["model_params"]["descriptor"]["precision"] = (
            "float32"
        )
        model_state[key] = model_state[key].double().fill_(1.6234567890123)
        model_state[peer_key] = model_state[key]
        torch.save(state_dict, alias_path)
        original = Path(alias_path).read_bytes()

        user_bias = [0.1, 3.2]
        main(["change-bias", alias_path, "-b", *map(str, user_bias), "-o", output_path])
        self.assertEqual(Path(alias_path).read_bytes(), original)
        self.assertTrue(state_dict["optimizer"]["state"])
        updated = torch.load(output_path, weights_only=True)
        self.assertEqual(set(updated), {"model"})
        self.assertNotIn("train_infos", updated["model"]["_extra_state"])
        with self.assertRaisesRegex(ValueError, "Cannot restart"):
            TrainingSource.load(restart_model=output_path)

        updated_state = updated["model"]
        self.assertEqual(
            updated_state[key].untyped_storage().data_ptr(),
            updated_state[peer_key].untyped_storage().data_ptr(),
        )
        torch.testing.assert_close(
            updated_state[key], model_state[key].cpu(), atol=0, rtol=0
        )
        updated_bias = updated_state["model.Default.atomic_model.out_bias"]
        self.assertEqual(updated_bias.device.type, "cpu")
        expected_bias = torch.as_tensor(
            user_bias, dtype=updated_bias.dtype, device=updated_bias.device
        ).view(updated_bias.shape)
        torch.testing.assert_close(updated_bias, expected_bias)


@pytest.mark.parametrize(
    ("suffix", "output_suffix", "exists"),
    [(".pte", ".pt", False), (".pt2", ".pt", True), (".pte", ".pt2", True)],
)
def test_change_bias_rejects_frozen_input(
    tmp_path: Path, suffix: str, output_suffix: str, exists: bool
) -> None:
    frozen = tmp_path / f"input{suffix}"
    frozen.write_bytes(b"invalid archive")
    output = tmp_path / f"output{output_suffix}"
    if exists:
        output.write_bytes(b"existing content")
    with pytest.raises(ValueError, match=r"Unsupported model file.*Expected \.pt"):
        main(
            [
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


def test_set_bias_saves_calibrated_grid(tmp_path: Path) -> None:
    """A newly sized reciprocal grid belongs to the selected task alone."""
    params = long_range_model()
    params["type_map"] = ["O", "H"]
    params["long_range"].update(periodic=True, k_grid_mode="fixed")
    models = {key: build(deepcopy(params)) for key in ("one", "two")}
    state = TaskModels(models, {"model_dict": dict.fromkeys(models, params)})
    source = tmp_path / "unsized.pt"
    output = tmp_path / "calibrated.pt"
    torch.save({"model": state.state_dict()}, source)
    main(
        [
            "change-bias",
            str(source),
            "-m",
            "set",
            "--task",
            "one",
            "-s",
            str(_WATER),
            "-o",
            str(output),
        ]
    )
    updated = checkpoint.read(output)
    calibrated = updated.restore("one")
    assert torch.all(calibrated.atomic_model.long_range.k_grid_bounds > 0)
    assert not updated.state["model.two.atomic_model.long_range.k_grid_bounds"].any()
    with open_session(output, task="one") as session:
        frames = _water_frames().take(slice(0, 1))
        result = session.predict(frames, outputs=("energy", "force", "virial"))
    assert all(np.isfinite(value).all() for value in result.values())


def test_physical_spin_bias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A bias edit shifts energy by physical counts and preserves virtual rows."""
    folder = tmp_path / "runs.pt"
    folder.mkdir()
    original = folder / "input.pt"
    output = folder / "input_updated.pt"
    config = _water_config()["model"]
    config["spin"] = {"use_spin": [True, False], "virtual_scale": [0.314]}
    model = build(config)
    bias = model.get_out_bias()
    bias[0, 2:, 0] = bias.new_tensor([8.0, 9.0])
    state = TaskModels(model, config).state_dict()
    # The spin mask comes from the configuration. Calibration must leave
    # ignored checkpoint entries intact even if their shapes differ.
    mask = "model.Default.spin_mask"
    state[mask] = torch.tensor([0])
    torch.save(state, original)
    initial = original.read_bytes()
    args = ["change-bias", str(original), "-b", "1", "-2"]
    main(args)
    updated = checkpoint.read(output)
    torch.testing.assert_close(updated.state[mask], state[mask])
    edited = updated.restore()
    torch.testing.assert_close(edited.get_out_bias()[0, 2:], bias[0, 2:])
    coords = bias.new_tensor([[[0, 0, 0], [0, 1, 0], [1, 0, 0]]])
    types = torch.tensor([[0, 1, 1]], device=bias.device)
    spins = torch.zeros_like(coords)
    spins[0, 0, 2] = 1
    before = forward_graph(model, coords, types, spin=spins)
    after = forward_graph(edited, coords, types, spin=spins)
    torch.testing.assert_close(after["energy"], before["energy"] - 3)
    for key in ("force", "virial", "force_mag"):
        torch.testing.assert_close(after[key], before[key])

    expected = output.read_bytes()

    def interrupted(state: dict, path: str) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("interrupted save")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(OSError, match="interrupted save"):
        main(args)
    assert original.read_bytes() == initial
    assert output.read_bytes() == expected


def test_bias_adjustment_with_frame_parameters() -> None:
    """Only absolute bias fitting recomputes the frame parameter statistics."""
    config = _water_config()["model"]
    config["descriptor"]["sel"] = [1, 1]
    config["fitting_net"]["numb_fparam"] = 1
    model = build(config).to(default_device()).eval()
    fitting = model.get_fitting_net()
    # Both H atoms compete for one slot at O in the first frame.
    # Both O atoms compete for one slot at H in the second.
    coord = np.array([[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 1.2, 0.0]]] * 2)
    atype = np.array([[0, 1, 1], [0, 0, 1]])
    sample = {
        "coord": coord,
        "atype": atype,
        "natoms": np.array([[3, 3, 1, 2], [3, 3, 2, 1]]),
        "fparam": np.array([[1.0], [5.0]]),
        "find_fparam": True,
        "energy": np.array([[5.0], [4.0]]),
        "find_energy": True,
    }
    change_model_out_bias(model, [sample], "set-by-statistic")
    np.testing.assert_allclose(to_numpy_array(fitting.fparam_avg), [3.0])
    np.testing.assert_allclose(to_numpy_array(model.get_out_bias()).ravel(), [1.0, 2.0])

    # Opposite residuals require opposite changes of 2 eV per O and -1 eV per H.
    sample["fparam"] = np.array([[2.0], [8.0]])
    prediction = forward_graph(
        model,
        torch.as_tensor(coord, device=default_device()),
        torch.as_tensor(atype, device=default_device()),
        fparam=torch.as_tensor(sample["fparam"], device=default_device()),
    )
    energy = to_numpy_array(prediction["energy"])
    residual = np.array([[0.0], [3.0]])
    first = TrainingTask("first", model, EnergyLoss(1.0))
    second = TrainingTask("second", deepcopy(model), EnergyLoss(1.0))
    first.sample = lambda: [{**sample, "energy": energy + residual}]
    second.sample = lambda: [{**sample, "energy": energy - residual}]
    change_model_out_bias_by_task([first, second])
    for task, bias in ((first, [3.0, 1.0]), (second, [-1.0, 3.0])):
        fitting = task.model.get_fitting_net()
        np.testing.assert_allclose(to_numpy_array(fitting.fparam_avg), [3.0])
        np.testing.assert_allclose(
            to_numpy_array(task.model.get_out_bias()).ravel(), bias
        )


def test_spin_fitting_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bias refit and a fresh fitting both include one virtual zero per atom."""
    monkeypatch.chdir(tmp_path)
    options = _water_config()
    config = options["model"]
    config["spin"] = {"use_spin": [True, False], "virtual_scale": [0.314]}
    config["fitting_net"]["numb_aparam"] = 1
    model_path = tmp_path / "spin.pt"
    checkpoint.write(model_path, build(config))
    data = write_system(
        tmp_path / "sites",
        np.array([0, 1]),
        [
            {
                "coord": np.array([[0, 0, 0, 1, 0, 0]], dtype=float),
                "box": np.eye(3).reshape(1, 9) * 7,
                "spin": np.array([[0, 0, 1, 0, 0, 0]], dtype=float),
                "aparam": np.array([[2.0, 4.0]]),
                "energy": np.array([4.0]),
            }
        ],
    )
    main(["change-bias", str(model_path), "-m", "set", "-s", data])
    calibrated = _load_model(str(tmp_path / "spin_updated.pt"))
    options["training"]["training_data"]["systems"] = [data]
    source = TrainingSource.load(finetune_model=str(model_path))
    trainer = Trainer(*resolve_training(options, source, source_task="RANDOM"))
    sites = [2.0, 4.0, 0.0, 0.0]
    try:
        for model in (calibrated, trainer.tasks["Default"].model):
            fitting = model.get_fitting_net()
            np.testing.assert_allclose(
                to_numpy_array(fitting.aparam_avg), np.mean(sites)
            )
            np.testing.assert_allclose(
                to_numpy_array(fitting.aparam_inv_std), 1 / np.std(sites)
            )
    finally:
        trainer.close()


class TestChangeBiasMultiTask(unittest.TestCase):
    """Test dp change-bias on one branch of a multi-task checkpoint."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmpdir)
        cls.data_file = str(_WATER)
        config = _make_multitask_config(
            _descriptor_se_e2_a, data_dir=cls.data_file, share_fitting=True
        )
        config["model"]["shared_dict"]["my_fitting"].update(
            numb_fparam=1, default_fparam=[1.0]
        )
        for data in config["training"]["data_dict"].values():
            del data["validation_data"], data["stat_file"]
        _train(config, cls.tmpdir)
        cls.model_path = os.path.join(cls.tmpdir, "model.ckpt.pt")
        cls.state = checkpoint.read(cls.model_path).state

    @staticmethod
    def _shared_storage(state: dict) -> list[list[str]]:
        """The groups of tensors of a state that share their storage."""
        groups: dict[int, list[str]] = {}
        for key, value in state.items():
            if torch.is_tensor(value):
                groups.setdefault(value.untyped_storage().data_ptr(), []).append(key)
        return sorted(sorted(keys) for keys in groups.values() if len(keys) > 1)

    def _changed(self, output_path: str) -> dict[str, torch.Tensor]:
        """Check storage aliases and return tensors whose values changed."""
        saved = checkpoint.read(output_path, include_progress=True)
        self.assertFalse(saved.progress)
        updated = saved.state
        self.assertEqual(set(updated), set(self.state))
        expected = self.state["_extra_state"].copy()
        expected.pop("train_infos")
        self.assertEqual(updated["_extra_state"], expected)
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
        # Disjoint views share an allocation but not their bias values.
        state = self.state.copy()
        keys = [f"model.model_{i}.atomic_model.out_bias" for i in (1, 2)]
        state[keys[0]], state[keys[1]] = torch.stack([state[key] for key in keys])
        source = Path(self.tmpdir) / "views.pt"
        checkpoint.write(source, state)
        args = ["change-bias", str(source), "--task", "model_1"]
        main([*args, "-b", *map(str, user_bias), "-o", output_path])
        changed = self._changed(output_path)
        self.assertEqual(list(changed), ["model.model_1.atomic_model.out_bias"])
        np.testing.assert_allclose(
            to_numpy_array(changed["model.model_1.atomic_model.out_bias"]).reshape(-1),
            user_bias,
        )

    def test_data_changes_one_branch(self) -> None:
        """Both fits retain the normalization pooled across the two tasks."""
        output_path = os.path.join(self.tmpdir, "model_data_bias.pt")
        calibration = Path(self.tmpdir) / "calibration"
        shutil.copytree(self.data_file, calibration)
        data = calibration / "set.000"
        fparam = np.array([[2.0], [6.0]])
        np.save(data / "fparam.npy", fparam)
        frames = _water_frames(calibration, fparam=fparam)
        labels = np.load(data / "energy.npy").reshape(-1)
        with open_session(self.model_path, task="model_2") as session:
            energies = session.predict(frames, outputs=("energy",))["energy"]

        # Both frames have the same composition. The minimum-norm solution
        # lies along its count vector and reproduces the mean target.
        counts = np.bincount(frames.atom_types)
        direction = counts / (counts @ counts)
        bias_key = "model.model_2.atomic_model.out_bias"
        original = to_numpy_array(self.state[bias_key]).ravel()
        args = ["change-bias", self.model_path, "--model-branch", "model_2"]
        for mode, expected in (
            ("change", original + direction * np.mean(labels - energies)),
            ("set", direction * labels.mean(dtype=np.float64)),
        ):
            main([*args, "-s", str(calibration), "-m", mode, "-o", output_path])
            changed = self._changed(output_path)
            np.testing.assert_allclose(
                to_numpy_array(changed[bias_key]).ravel(),
                expected,
                rtol=1e-10,
                atol=1e-10,
            )
            permitted = {bias_key}
            if mode == "set":
                permitted.add("model.model_2.atomic_model.out_std")
            self.assertLessEqual(set(changed), permitted)

    def test_branch_is_required(self) -> None:
        output_path = os.path.join(self.tmpdir, "model_refused.pt")
        for branch, reason in (
            ([], "Select a task from"),
            (["--head", "model_3"], "Unknown task"),
        ):
            args = ["change-bias", self.model_path, *branch]
            with self.assertRaisesRegex(ValueError, reason):
                main([*args, "-b", "0.1", "3.2", "-o", output_path])


def test_bias_change_selects_the_branch(tmp_path: Path) -> None:
    """A bias change of one branch keeps the other branch and every task."""
    models, params = expert_tasks()
    checkpoint, output = tmp_path / "moe.pt", tmp_path / "bias.pt"
    save_checkpoint(checkpoint, models, {"model_dict": params})
    change_bias(
        str(checkpoint),
        bias_value=[0.1, 0.2, 0.3],
        task="gas",
        output=str(output),
    )
    before, after = (
        torch.load(path, map_location=default_device(), weights_only=True)["model"]
        for path in (checkpoint, output)
    )
    assert before.keys() == after.keys()
    assert before["_extra_state"] == after["_extra_state"]
    changed = [
        key
        for key in before
        if key != "_extra_state" and not torch.equal(before[key], after[key])
    ]
    assert changed == ["model.gas.atomic_model.out_bias"]
    np.testing.assert_allclose(
        after[changed[0]].detach().cpu().numpy().reshape(-1), [0.1, 0.2, 0.3]
    )
