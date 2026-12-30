# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model transfer and fine-tuning from checkpoints and exported artifacts."""

import json
import os
import shutil
import tempfile
import unittest
from copy import (
    deepcopy,
)

import numpy as np
import torch

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.paths import (
    process_systems,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.stats.samples import (
    make_stat_input,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.model import (
    get_model,
)
from deepmd.model.state import (
    ModelState,
)
from deepmd.train.checkpoint import (
    TrainingSource,
)
from deepmd.train.commands import (
    get_trainer,
)
from deepmd.train.finetune import (
    get_finetune_rules,
    transfer_finetune_weights,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .model.test_graph_export_with_comm import (
    DPA2_CONFIG,
)

EXAMPLE_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "examples",
    "water",
)

energy_data_requirement = [
    DataRequirementItem("energy", ndof=1, atomic=False, must=False, high_prec=True),
    DataRequirementItem("force", ndof=3, atomic=True, must=False, high_prec=False),
    DataRequirementItem("virial", ndof=9, atomic=False, must=False, high_prec=False),
    DataRequirementItem("atom_ener", ndof=1, atomic=True, must=False, high_prec=False),
    DataRequirementItem(
        "atom_pref", ndof=1, atomic=True, must=False, high_prec=False, repeat=3
    ),
]


model_se_e2_a = {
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
}

model_dpa1 = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa1",
        "sel": 18,
        "rcut_smth": 0.50,
        "rcut": 3.00,
        "neuron": [8, 16],
        "axis_neuron": 4,
        "attn": 4,
        "attn_layer": 2,
        "attn_dotr": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [16, 16],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 1,
}


def _subsample_data(src_dir: str, dst_dir: str, nframes: int = 2) -> None:
    """Copy a data system, keeping only the first *nframes* frames."""
    import shutil as _shutil

    _shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
    set_dir = os.path.join(dst_dir, "set.000")
    for name in os.listdir(set_dir):
        if name.endswith(".npy"):
            arr = np.load(os.path.join(set_dir, name))
            np.save(os.path.join(set_dir, name), arr[:nframes])


def _make_config(data_dir: str, model_params: dict, numb_steps: int = 1) -> dict:
    """Build a minimal config dict for finetune tests."""
    config = {
        "model": deepcopy(model_params),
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
                "batch_size": 2,
            },
            "validation_data": {
                "systems": [os.path.join(data_dir, "data_0")],
                "batch_size": 2,
                "numb_btch": 1,
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": numb_steps,
        },
    }
    return config


def _example_data_dir() -> str:
    data_dir = os.path.join(EXAMPLE_DIR, "data")
    if not os.path.isdir(data_dir):
        raise unittest.SkipTest(f"Example data not found: {data_dir}")
    return data_dir


class FinetuneTest:
    """Mixin with model-level finetune tests."""

    def test_finetune_change_out_bias(self) -> None:
        """Train model -> randomize bias -> change_out_bias -> verify shift."""
        # get data
        type_map = self.config["model"]["type_map"]
        data_systems = process_systems(
            self.config["training"]["training_data"]["systems"]
        )
        data = DeepmdDataSystem(
            systems=data_systems,
            batch_size=1,
            test_size=1,
            type_map=type_map,
            trn_all_set=True,
        )
        data.add_data_requirements(energy_data_requirement)
        sampled = make_stat_input(data, nbatches=1)

        # make sampled of multiple frames with different atom numbs
        numb_atom = sampled[0]["atype"].shape[1]
        small_numb_atom = numb_atom // 2
        small_atom_data = deepcopy(sampled[0])
        # The data store flattens the atom and Cartesian axes for each frame.
        nframes = small_atom_data["coord"].shape[0]
        coord_3d = small_atom_data["coord"].reshape(nframes, numb_atom, 3)
        small_atom_data["coord"] = coord_3d[:, :small_numb_atom, :].reshape(
            nframes, small_numb_atom * 3
        )
        small_atom_data["atype"] = small_atom_data["atype"][:, :small_numb_atom]
        scale_pref = float(small_numb_atom / numb_atom)
        small_atom_data["energy"] *= scale_pref
        small_atom_data["natoms"][:, :2] = small_numb_atom
        # recount per-type atoms
        atype_flat = small_atom_data["atype"][0]
        for ii in range(len(type_map)):
            small_atom_data["natoms"][:, 2 + ii] = np.sum(atype_flat == ii)
        sampled = [sampled[0], small_atom_data]

        # get model and randomize bias
        config = deepcopy(self.config)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)
        model = get_model(config["model"]).to(DEVICE)

        old_bias = model.get_out_bias()
        rng = np.random.default_rng(42)
        random_bias = rng.standard_normal(to_numpy_array(old_bias).shape).astype(
            to_numpy_array(old_bias).dtype
        )
        model.set_out_bias(random_bias)
        energy_bias_before = to_numpy_array(model.get_out_bias())[0]

        # Run inference BEFORE bias change (need original model predictions)
        model.eval()
        origin_type_map = type_map
        full_type_map = type_map
        sorter = np.argsort(full_type_map)
        idx_type_map = sorter[
            np.searchsorted(full_type_map, origin_type_map, sorter=sorter)
        ]
        ntest = 1

        # model inference (coord needs requires_grad for force via autograd.grad)
        coord0 = torch.tensor(
            sampled[0]["coord"][:ntest], dtype=torch.float64, device=DEVICE
        ).requires_grad_(True)
        atype0 = torch.tensor(
            sampled[0]["atype"][:ntest], dtype=torch.int64, device=DEVICE
        )
        box0 = torch.tensor(
            sampled[0]["box"][:ntest], dtype=torch.float64, device=DEVICE
        )
        coord1 = torch.tensor(
            sampled[1]["coord"][:ntest], dtype=torch.float64, device=DEVICE
        ).requires_grad_(True)
        atype1 = torch.tensor(
            sampled[1]["atype"][:ntest], dtype=torch.int64, device=DEVICE
        )
        box1 = torch.tensor(
            sampled[1]["box"][:ntest], dtype=torch.float64, device=DEVICE
        )

        energy = model(coord0, atype0, box0)["energy"].detach().cpu().numpy()
        energy_small = model(coord1, atype1, box1)["energy"].detach().cpu().numpy()

        # Now change energy bias
        model.change_out_bias(
            sampled,
            bias_adjust_mode="change-by-statistic",
        )
        energy_bias_after = to_numpy_array(model.get_out_bias())[0]

        # compute ground-truth bias change via least squares
        atom_nums = np.tile(
            np.bincount(sampled[0]["atype"][0].astype(int))[idx_type_map],
            (ntest, 1),
        )
        atom_nums_small = np.tile(
            np.bincount(sampled[1]["atype"][0].astype(int))[idx_type_map],
            (ntest, 1),
        )
        atom_nums = np.concatenate([atom_nums, atom_nums_small], axis=0)

        energy_diff = sampled[0]["energy"][:ntest] - energy
        energy_diff_small = sampled[1]["energy"][:ntest] - energy_small
        energy_diff = np.concatenate([energy_diff, energy_diff_small], axis=0)

        finetune_shift = (
            energy_bias_after[idx_type_map] - energy_bias_before[idx_type_map]
        ).ravel()
        ground_truth_shift = np.linalg.lstsq(atom_nums, energy_diff, rcond=None)[
            0
        ].reshape(-1)

        np.testing.assert_almost_equal(finetune_shift, ground_truth_shift, decimal=10)


class TestEnergyModelSeA(FinetuneTest, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data_dir = _example_data_dir()
        cls.data_dir = data_dir
        cls.config = _make_config(data_dir, model_se_e2_a)


class TestEnergyModelDPA1(FinetuneTest, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data_dir = _example_data_dir()
        cls._tmpdir = tempfile.mkdtemp(prefix="dp_ft_dpa1_data_")
        _subsample_data(
            os.path.join(data_dir, "data_0"),
            os.path.join(cls._tmpdir, "data_0"),
        )
        cls.data_dir = cls._tmpdir
        cls.config = _make_config(cls._tmpdir, model_dpa1)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def test_finetune_change_type(self) -> None:
        """Independent tasks preserve predictions when remapping one source head."""
        data_types = self.config["model"]["type_map"]
        systems = process_systems(self.config["training"]["training_data"]["systems"])
        data = DeepmdDataSystem(
            systems=systems,
            batch_size=1,
            test_size=1,
            type_map=data_types,
            trn_all_set=True,
        )
        data.add_data_requirements(energy_data_requirement)
        frame = make_stat_input(data, nbatches=1)[0]
        box = torch.tensor(frame["box"][:1], dtype=torch.float64, device=DEVICE)
        coords = torch.tensor(frame["coord"][:1], dtype=torch.float64, device=DEVICE)
        types = torch.tensor(frame["atype"][:1], dtype=torch.int64, device=DEVICE)

        def predict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
            indices = torch.tensor(
                [model.get_type_map().index(name) for name in data_types], device=DEVICE
            )
            model.eval()
            return model(coords.clone().requires_grad_(True), indices[types], box=box)

        # The graph path uses unordered atomic additions on CUDA.
        tol = 1e-10 if DEVICE.type == "cpu" else 1e-5
        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_type_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        config = deepcopy(self.config)
        config["model"]["type_map"] = ["O", "H", "B"]
        config["model"]["descriptor"]["exclude_types"] = [[0, 0], [2, 2]]
        trainer = get_trainer(normalize(update_deepmd_input(config, warning=False)))
        trainer.run()
        reference = predict(trainer.tasks["Default"].model)
        source = TrainingSource.load(finetune_model="model.ckpt.pt")

        # All branches draw from the same checkpoint. In particular, a type
        # dropped from one branch must still be available in the next.
        maps = {
            "original": ["O", "H", "B"],
            "permuted": ["H", "O", "B"],
            "subset": ["H", "O"],
            "extended": ["H", "X1", "X2", "O", "B"],
        }
        ft = deepcopy(self.config)
        training = ft["training"]
        dataset = {
            key: training.pop(key) for key in ("training_data", "validation_data")
        }
        loss = ft.pop("loss")
        model_params = ft.pop("model")
        training["data_dict"] = {key: deepcopy(dataset) for key in maps}
        training["model_prob"] = dict.fromkeys(maps, 1 / len(maps))
        ft["loss_dict"] = {key: deepcopy(loss) for key in maps}
        branches = {
            key: {**model_params, "type_map": names, "finetune_head": "Default"}
            for key, names in maps.items()
        }
        ft["model"], links = get_finetune_rules(source, {"model_dict": branches})
        ft = normalize(update_deepmd_input(ft, warning=False), multi_task=True)
        tuned = get_trainer(ft, source=source, finetune_links=links)
        self.addCleanup(tuned._close_data_systems)
        adjusted = predict(tuned.tasks["original"].model)
        for key, task in tuned.tasks.items():
            target = task.model
            with self.subTest(task=key):
                self.assertEqual(target.get_type_map(), maps[key])
                # A direct type change preserves the energy. Fine-tuning
                # adjusts only its per-element constant for the target data.
                direct = get_model(deepcopy(source.model_params)).to(DEVICE)
                ModelState(direct).load_state_dict(source.model_state)
                direct.change_type_map(maps[key], model_with_new_type_stat=target)
                raw = predict(direct)
                result = predict(target)
                for field in ("energy", "force", "virial"):
                    torch.testing.assert_close(
                        raw[field], reference[field], rtol=tol, atol=tol
                    )
                    expected = adjusted if field == "energy" else reference
                    torch.testing.assert_close(
                        result[field], expected[field], rtol=tol, atol=tol
                    )


class TestFinetuneCLI(unittest.TestCase):
    """Fine-tune checkpoints and exports of the same source model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = _example_data_dir()
        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_source_")
        cls.addClassCleanup(workdir.cleanup)
        previous = os.getcwd()
        os.chdir(workdir.name)
        try:
            config = _make_config(cls.data_dir, model_se_e2_a)
            config = normalize(update_deepmd_input(config, warning=False))
            trainer = get_trainer(config)
            trainer.run()
            cls.checkpoint = os.path.join(workdir.name, "model.ckpt.pt")
            assert os.path.isfile(cls.checkpoint), "Pretrained checkpoint not found"
        finally:
            os.chdir(previous)

    def _assert_inherited_weights_match(
        self,
        ft_state: dict,
        pre_state: dict,
        random_fitting: bool = False,
    ) -> None:
        """Assert that inherited weights in finetuned model match pretrained.

        Descriptor weights must always match.  Fitting weights must match
        unless ``random_fitting`` is True.  ``_extra_state`` and out_bias
        (adjusted by bias computation) are skipped.
        """
        for key in ft_state:
            if key == "_extra_state":
                continue
            if key not in pre_state:
                continue
            if ".descriptor." in key:
                torch.testing.assert_close(
                    ft_state[key],
                    pre_state[key],
                    msg=f"Descriptor weight {key} should match pretrained",
                )
            elif ".fitting" in key:
                if not random_fitting:
                    torch.testing.assert_close(
                        ft_state[key],
                        pre_state[key],
                        msg=f"Fitting weight {key} should match pretrained",
                    )
                else:
                    # random_fitting: network weights must differ
                    # (bias_atom_e is set by bias adjustment, not random init)
                    if ft_state[key].is_floating_point() and "bias_atom_e" not in key:
                        self.assertFalse(
                            torch.equal(ft_state[key], pre_state[key]),
                            msg=f"Fitting weight {key} should NOT match pretrained "
                            f"when random_fitting=True",
                        )

    def _check_finetune_artifact(self, suffix: str) -> None:
        """Reuse one pretrained artifact for both CLI configuration policies."""
        from deepmd.export.checkpoint import (
            export_checkpoint,
        )

        tmpdir = tempfile.mkdtemp(prefix="dp_ft_cli_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            checkpoint = self.checkpoint
            pretrained = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
            pretrained = pretrained["model"] if "model" in pretrained else pretrained
            artifact = checkpoint
            if suffix != ".pt":
                artifact = os.path.join(tmpdir, "pretrained" + suffix)
                export_checkpoint(model=checkpoint, output=artifact)
            self.assertTrue(os.path.exists(artifact))

            for use_pretrain_script in (False, True):
                with self.subTest(use_pretrain_script=use_pretrain_script):
                    output_dir = os.path.join(tmpdir, str(use_pretrain_script))
                    os.mkdir(output_dir)
                    os.chdir(output_dir)
                    self._run_finetune_cli(artifact, pretrained, use_pretrain_script)
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def _run_finetune_cli(
        self, artifact: str, pretrained: dict, use_pretrain_script: bool
    ) -> None:
        """Fine-tune in an isolated output directory and verify the chosen policy."""
        from deepmd.main import (
            main,
        )

        model_params = deepcopy(model_se_e2_a)
        if use_pretrain_script:
            model_params["descriptor"]["neuron"] = [4, 8]
        config = _make_config(self.data_dir, model_params)
        if not use_pretrain_script:
            config["learning_rate"]["start_lr"] = 1e-30
            config["learning_rate"]["stop_lr"] = 1e-30
        with open("finetune_input.json", "w") as handle:
            json.dump(config, handle)
        if not use_pretrain_script and artifact.endswith((".pte", ".pt2")):
            with self.assertRaisesRegex(ValueError, "restart"):
                main(["train", "finetune_input.json", "--restart", artifact])
        flags = ["train", "finetune_input.json", "--finetune", artifact]
        if use_pretrain_script:
            flags.append("--use-pretrain-script")
        main([*flags, "--skip-neighbor-stat"])

        self.assertTrue(os.path.exists("model.ckpt.pt"))
        state = torch.load("model.ckpt.pt", map_location=DEVICE, weights_only=True)
        state = state["model"] if "model" in state else state
        self.assertIn("_extra_state", state)
        if use_pretrain_script:
            with open("out.json") as handle:
                output_config = json.load(handle)
            self.assertEqual(
                output_config["model"]["descriptor"]["neuron"],
                model_se_e2_a["descriptor"]["neuron"],
            )
        else:
            self._assert_inherited_weights_match(state, pretrained)
            biases = []
            for model_state in (pretrained, state):
                model = get_model(model_state["_extra_state"]["model_params"]).to(
                    DEVICE
                )
                wrapper = ModelState(model)
                wrapper.load_state_dict(model_state)
                biases.append(tuple(model.get_out_bias().shape))
            self.assertEqual(*biases)

    def test_finetune_cli(self) -> None:
        """Fine-tune a checkpoint with explicit or pretrained model configuration."""
        self._check_finetune_artifact(".pt")

    def test_finetune_from_pte(self) -> None:
        """Fine-tune a .pte artifact under both configuration policies."""
        self._check_finetune_artifact(".pte")

    def test_finetune_from_pt2(self) -> None:
        """Fine-tune a .pt2 artifact under both configuration policies."""
        self._check_finetune_artifact(".pt2")

    def test_finetune_shared_random_fitting(self) -> None:
        """Fresh tasks share trained weights and receive unoccupied case codes."""
        from deepmd.config.multi_task import (
            preprocess_shared_params,
        )
        from deepmd.train.training import (
            Trainer,
        )

        from .test_multitask import (
            _make_multitask_config,
        )

        workdir = tempfile.TemporaryDirectory(prefix="dp_ft_shared_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        config = _make_multitask_config(model_se_e2_a["descriptor"], share_fitting=True)
        config["model"]["shared_dict"]["my_fitting"]["dim_case_embd"] = 3
        config["model"]["model_dict"]["model_1"]["finetune_head"] = "RANDOM"

        def finetune(checkpoint: str) -> Trainer:
            target = deepcopy(config)
            target["model"], shared = preprocess_shared_params(target["model"])
            source = TrainingSource.load(finetune_model=checkpoint)
            target["model"], rules = get_finetune_rules(source, target["model"])
            trainer = get_trainer(
                normalize(update_deepmd_input(target, warning=False), multi_task=True),
                source=source,
                finetune_links=rules,
                shared_links=shared,
            )
            self.addCleanup(trainer._close_data_systems)
            return trainer

        # The initial pair selects RANDOM explicitly and implicitly.
        initial = finetune(self.checkpoint)
        left, right = (task.model.get_fitting_net() for task in initial.tasks.values())
        self.assertIs(left.nets, right.nets)
        eye = torch.eye(3, dtype=left.case_embd.dtype, device=DEVICE)
        codes = torch.stack([left.case_embd, right.case_embd])
        torch.testing.assert_close(codes, eye[:2])
        initial.run()

        # Only model_2 inherits its network and code. The implicit RANDOM task
        # sorts before the owner and takes the first available column.
        training = config["training"]
        for tasks in (
            config["model"]["model_dict"],
            config["loss_dict"],
            training["model_prob"],
            training["data_dict"],
        ):
            tasks["model_0"] = deepcopy(tasks["model_2"])
        training["data_dict"]["model_0"]["stat_file"] = "./stat_files/model_0"
        trainer = finetune("model.ckpt.pt")
        fittings = [task.model.get_fitting_net() for task in trainer.tasks.values()]
        for fitting in fittings[1:]:
            self.assertIs(fitting.nets, fittings[0].nets)
        torch.testing.assert_close(
            fittings[0].nets.state_dict(), right.nets.state_dict()
        )
        codes = torch.stack([fit.case_embd for fit in fittings])
        torch.testing.assert_close(codes, eye[[2, 1, 0]])

    def test_finetune_random_fitting(self) -> None:
        """Finetune with --model-branch RANDOM -> descriptor from pretrained, fitting random."""
        tmpdir = tempfile.mkdtemp(prefix="dp_ft_random_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            ckpt_path = self.checkpoint
            ft_config = _make_config(self.data_dir, model_se_e2_a, numb_steps=1)
            ft_config = update_deepmd_input(ft_config, warning=False)
            ft_config = normalize(ft_config)
            source = TrainingSource.load(finetune_model=ckpt_path)
            ft_config["model"], finetune_links = get_finetune_rules(
                source,
                ft_config["model"],
                model_branch="RANDOM",
            )

            # Verify finetune rule has random_fitting=True
            self.assertTrue(finetune_links["Default"].get_random_fitting())

            trainer_ft = get_trainer(
                ft_config,
                source=source,
                finetune_links=finetune_links,
            )

            # Load pretrained weights for comparison
            pretrained_state = torch.load(
                ckpt_path, map_location=DEVICE, weights_only=True
            )
            if "model" in pretrained_state:
                pretrained_state = pretrained_state["model"]
            pretrained_model = get_model(
                pretrained_state["_extra_state"]["model_params"]
            ).to(DEVICE)
            pretrained_wrapper = ModelState(pretrained_model)
            pretrained_wrapper.load_state_dict(pretrained_state)

            # Descriptor weights should match; fitting should NOT
            ft_state = trainer_ft.wrapper.state_dict()
            pre_state = pretrained_wrapper.state_dict()
            self._assert_inherited_weights_match(
                ft_state, pre_state, random_fitting=True
            )
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestFinetuneComposition(unittest.TestCase):
    """Transfer weights across compatible changes in model composition."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = _example_data_dir()

    def _train_pretrained(self, config: dict, tmpdir: str) -> str:
        trainer = get_trainer(config)
        trainer.run()
        ckpt = os.path.join(tmpdir, "model.ckpt.pt")
        self.assertTrue(os.path.exists(ckpt), "Pretrained checkpoint not found")
        return ckpt

    def test_finetune_permuted_child(self) -> None:
        """Keep the parent's bias order and the learned child's local type order."""
        plain = deepcopy(DPA2_CONFIG)
        plain["descriptor"]["seed"] = 1
        plain["descriptor"]["repinit"]["set_davg_zero"] = False
        composed = {
            "type": "linear_ener",
            "type_map": ["O", "H"],
            "models": [{**plain, "type_map": ["H", "O"]}],
        }
        model = get_model(plain).to(DEVICE).eval()
        model.atomic_model.descriptor.repinit["davg"][1, :, 0] = 0.75
        bias = model.atomic_model.out_bias
        bias[0, :, 0] = bias.new_tensor([3.0, 5.0])
        coords = bias.new_tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
        types = torch.tensor([[0, 1, 1]], device=DEVICE)
        reference = model(coords.clone().requires_grad_(), types)

        # Cross both model boundaries and change a child's order in place.
        params = plain
        for target in (composed, {**composed, "models": [plain]}, plain):
            source = TrainingSource(
                path="",
                mode="finetune",
                model_params=params,
                model_state=ModelState(model, model_params=params).state_dict(),
            )
            params, rules = get_finetune_rules(
                source, target, change_model_params=False
            )
            model = get_model(params).to(DEVICE).eval()
            transfer_finetune_weights(source, model, params, rules["Default"])
            torch.testing.assert_close(model.atomic_model.out_bias, bias)
            result = model(coords.clone().requires_grad_(), types)
            for key in ("energy", "force", "virial"):
                torch.testing.assert_close(result[key], reference[key])

    def _finetune_across_bridging(
        self,
        source_bridged: bool,
        model_branch: str = "",
    ) -> None:
        """Fine-tune between a plain DPA4C model and its ZBL-bridged composition.

        The composition holds the learned descriptor and fitting net as its
        first sub-model, so the weights of that part come from the checkpoint
        although their path differs; a RANDOM fitting takes the descriptor
        alone and computes the output statistics of the new fitting. A plain
        checkpoint records no contact edges, so a bridged target keeps the
        covalent bond lengths its clamp starts from.
        """
        plain = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 8,
                "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "seed": 1},
            "data_stat_nbatch": 1,
        }
        bridged = {**deepcopy(plain), "bridging_method": "zbl"}
        source, target = (bridged, plain) if source_bridged else (plain, bridged)
        source_path, target_path = (
            (".atomic_model.models.0.", ".atomic_model.")
            if source_bridged
            else (".atomic_model.", ".atomic_model.models.0.")
        )
        tmpdir = tempfile.mkdtemp(prefix="dp_ft_bridged_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = normalize(
                update_deepmd_input(
                    _make_config(self.data_dir, source, numb_steps=1), warning=False
                )
            )
            ckpt_path = self._train_pretrained(config, tmpdir)

            ft_config = normalize(
                update_deepmd_input(
                    _make_config(self.data_dir, target, numb_steps=1), warning=False
                )
            )
            source = TrainingSource.load(finetune_model=ckpt_path)
            ft_config["model"], finetune_links = get_finetune_rules(
                source, ft_config["model"], model_branch=model_branch
            )
            trainer_ft = get_trainer(
                ft_config,
                source=source,
                finetune_links=finetune_links,
            )

            pretrained_state = torch.load(
                ckpt_path, map_location=DEVICE, weights_only=True
            )["model"]
            ft_state = trainer_ft.wrapper.state_dict()
            parts = ["descriptor."]
            if model_branch != "RANDOM":
                parts.append("fitting_net.")
            edges = [key for key in ft_state if key.endswith(".contact_clamp.edges")]
            records = [
                key for key in ft_state if key.endswith(".contact_clamp.contacts")
            ]
            learned = [
                key
                for key in ft_state
                if any(f"{target_path}{part}" in key for part in parts)
                and key not in edges + records
            ]
            self.assertTrue(learned)
            for key in learned:
                torch.testing.assert_close(
                    ft_state[key],
                    pretrained_state[key.replace(target_path, source_path)],
                    msg=f"{key} should come from the checkpoint",
                )
            # Only a bridged target has a clamp, and a plain source recorded
            # no edges for it to inherit.
            self.assertEqual(len(edges), 0 if source_bridged else 1)
            for key in edges:
                torch.testing.assert_close(
                    ft_state[key],
                    torch.as_tensor(
                        ContactClamp.initial_edges(["O", "H"]),
                        dtype=ft_state[key].dtype,
                        device=ft_state[key].device,
                    ),
                    msg=f"{key} should start from the covalent bond lengths",
                )
            self.assertEqual(len(records), len(edges))
            for key in records:
                self.assertTrue(torch.isinf(ft_state[key]).all(), key)
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_finetune_plain_into_bridged(self) -> None:
        """A plain DPA4C checkpoint fine-tunes into its ZBL-bridged composition."""
        self._finetune_across_bridging(source_bridged=False)

    def test_finetune_bridged_into_plain(self) -> None:
        """A ZBL-bridged DPA4C checkpoint fine-tunes into the plain model."""
        self._finetune_across_bridging(source_bridged=True)

    def test_finetune_random_fitting_into_bridged(self) -> None:
        """A RANDOM fitting of a bridged target takes the plain descriptor."""
        self._finetune_across_bridging(source_bridged=False, model_branch="RANDOM")

    @staticmethod
    def _long_range_model() -> dict:
        return {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 4,
                "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "seed": 1},
            "data_stat_nbatch": 1,
            "long_range": {
                "type": "latent_charge",
                "charge_net": {"neuron": [8], "seed": 1},
                "kernel": {"type": "les", "alpha": 1.0},
                "charge_constraint": {"source": "neutral"},
                "periodic": True,
                "k_grid_mode": "fixed",
            },
        }

    def test_shared_long_range_statistics(self) -> None:
        """Share learned readouts and keep each task's case and reciprocal grid."""
        from deepmd.config.multi_task import (
            preprocess_shared_params,
        )
        from deepmd.dpmodel.neighbor.graph import (
            k_grid_bounds_of_cells,
        )

        from .test_multitask import (
            _make_multitask_config,
        )

        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        target = self._long_range_model()
        target["long_range"]["kernel"]["alpha"] = 0.25
        data_dir = os.path.join(self.data_dir, "data_0")
        boxes = np.load(os.path.join(data_dir, "set.000", "box.npy"))
        config = _make_multitask_config(target["descriptor"], data_dir=data_dir)
        config["training"]["model_prob"] = {"model_1": 0.25, "model_2": 0.75}
        model = config["model"]
        model["shared_dict"]["readout"] = target["long_range"]
        for key, value in (("model_1", 2.0), ("model_2", 6.0)):
            task = model["model_dict"][key]
            task["long_range"] = "readout"
            task["fitting_net"].update(
                numb_fparam=1, default_fparam=[value], dim_case_embd=2
            )
        config["model"], links = preprocess_shared_params(model)
        config = normalize(update_deepmd_input(config, warning=False), multi_task=True)

        # The first task adds a long-range module to an inherited local head.
        # A trained module from the second task must take priority over it.
        for mode in ("fixed", "ragged", None):
            with self.subTest(pretrained_grid=mode):
                params = deepcopy(config["model"]["model_dict"])
                del params["model_1"]["long_range"]
                if mode is None:
                    del params["model_2"]["long_range"]
                else:
                    params["model_2"]["long_range"]["k_grid_mode"] = mode
                models = {key: get_model(deepcopy(p)) for key, p in params.items()}
                models["model_1"].set_case_embd(1)
                models["model_2"].set_case_embd(0)
                readout = models["model_2"].atomic_model.long_range
                if readout is not None:
                    readout.charge_net.fparam_avg.fill_(17.0)
                    if mode == "fixed":
                        readout.k_grid_bounds.fill_(23)
                    with torch.no_grad():
                        readout.kernel.log_alpha.zero_()
                        next(readout.charge_net.nets.parameters()).fill_(1.2)
                state = ModelState(models, {"model_dict": params})
                source = TrainingSource(
                    path="",
                    mode="finetune",
                    model_params=state.model_params,
                    model_state=state.state_dict(),
                )
                cfg = deepcopy(config)
                cfg["model"], rules = get_finetune_rules(
                    source, cfg["model"], change_model_params=False
                )
                trainer = get_trainer(
                    cfg, source=source, finetune_links=rules, shared_links=links
                )
                self.addCleanup(trainer._close_data_systems)
                left, right = (
                    task.model.atomic_model.long_range
                    for task in trainer.tasks.values()
                )
                self.assertIs(left.charge_net.nets, right.charge_net.nets)
                self.assertIs(left.charge_net.fparam_avg, right.charge_net.fparam_avg)
                self.assertIs(left.kernel, right.kernel)
                self.assertIsNot(left.k_grid_bounds, right.k_grid_bounds)
                avg = left.charge_net.fparam_avg
                expected = 17.0 if readout is not None else 5.0
                torch.testing.assert_close(avg, avg.new_tensor([expected]))
                cutoff = left.kernel.kspace_cutoff(left.kspace_tolerance)
                bounds = k_grid_bounds_of_cells(boxes, cutoff).max(axis=0)
                torch.testing.assert_close(
                    left.k_grid_bounds, left.k_grid_bounds.new_tensor(bounds)
                )
                torch.testing.assert_close(
                    right.k_grid_bounds,
                    readout.k_grid_bounds if mode == "fixed" else left.k_grid_bounds,
                )
                for key, task in trainer.tasks.items():
                    torch.testing.assert_close(
                        task.model.atomic_model.long_range.charge_net.case_embd,
                        models[key].get_fitting_net().case_embd,
                    )
                if readout is not None:
                    torch.testing.assert_close(
                        left.kernel.log_alpha, readout.kernel.log_alpha
                    )
                    torch.testing.assert_close(
                        left.charge_net.nets.state_dict(),
                        readout.charge_net.nets.state_dict(),
                    )

    def test_finetune_short_range_into_long_range(self) -> None:
        """A checkpoint without a long-range module fine-tunes into one with it.

        The descriptor and the fitting net come from the checkpoint, while the
        new periodic module starts from its initialization and takes the
        input statistics of the fine-tuning data, here the bounds of its fixed
        k grid, before the bias adjustment evaluates the complete model.
        """
        target = self._long_range_model()
        plain = deepcopy(target)
        del plain["long_range"]
        tmpdir = tempfile.mkdtemp(prefix="dp_ft_long_range_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = normalize(
                update_deepmd_input(
                    _make_config(self.data_dir, plain, numb_steps=1), warning=False
                )
            )
            ckpt_path = self._train_pretrained(config, tmpdir)
            ft_config = normalize(
                update_deepmd_input(
                    _make_config(self.data_dir, target, numb_steps=1), warning=False
                )
            )
            source = TrainingSource.load(finetune_model=ckpt_path)
            ft_config["model"], finetune_links = get_finetune_rules(
                source, ft_config["model"]
            )
            trainer_ft = get_trainer(
                ft_config,
                source=source,
                finetune_links=finetune_links,
            )
            pretrained_state = torch.load(
                ckpt_path, map_location=DEVICE, weights_only=True
            )["model"]
            ft_state = trainer_ft.wrapper.state_dict()
            learned = [
                key
                for key in ft_state
                if ".descriptor." in key
                or (".fitting_net." in key and "bias_atom_e" not in key)
            ]
            self.assertTrue(learned)
            for key in learned:
                torch.testing.assert_close(ft_state[key], pretrained_state[key])
            long_range = trainer_ft.tasks["Default"].model.atomic_model.long_range
            self.assertTrue(torch.all(long_range.k_grid_bounds > 0))
            trainer_ft.run()
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)


# Native-spin descriptors, paired with the fitting types they require. Each
# descriptor entry is deliberately tiny: these tests inspect the parameter tree
# of a freshly built model, not its predictions.
_NATIVE_SPIN_DESCRIPTORS = {
    "dpa4": (
        {
            "type": "dpa4",
            "rcut": 4.0,
            "sel": 8,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": 1,
            "precision": "float64",
            "seed": 17,
        },
        "dpa4_ener",
    ),
    "dpa4c": (
        {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 8,
            "precision": "float64",
            "seed": 17,
        },
        "ener",
    ),
}


def _native_spin_config(descriptor_key: str, use_spin: list[bool]) -> dict:
    """Build a native-spin model config over the type map ``["Fe", "C"]``."""
    descriptor, fitting_type = _NATIVE_SPIN_DESCRIPTORS[descriptor_key]
    config = {
        "type_map": ["Fe", "C"],
        "descriptor": deepcopy(descriptor),
        "fitting_net": {
            "type": fitting_type,
            "neuron": [8],
            "precision": "float64",
            "seed": 19,
        },
        "spin": {"use_spin": use_spin, "scheme": "native"},
    }
    if descriptor_key == "dpa4":
        config["type"] = "dpa4"
    return config


class TestNativeSpinGateNotInherited(unittest.TestCase):
    """The per-type spin gate is rebuilt from the configuration, never inherited.

    A native-spin model is commonly pretrained on a corpus that declares no
    magnetic species and then fine-tuned on a magnetic one. Both models are
    native-spin, so their parameter trees agree and transfer wholesale, but the
    gate that ``use_spin`` produces is not model state: adopting the pretraining
    copy leaves it all zero, which silences the spin channel and pins the
    magnetic force at exactly zero for the whole fine-tuning run.
    """

    @staticmethod
    def _gates(model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Return every per-type spin gate of *model*, keyed by buffer name."""
        return {
            name: buffer
            for name, buffer in model.named_buffers()
            if name.endswith("spin_mask")
        }

    def test_gate_is_rebuilt_not_inherited(self) -> None:
        for descriptor_key in _NATIVE_SPIN_DESCRIPTORS:
            with self.subTest(descriptor=descriptor_key):
                pretrained = get_model(
                    _native_spin_config(descriptor_key, [False, False])
                )
                finetuned = get_model(
                    _native_spin_config(descriptor_key, [True, False])
                )

                # Being configuration-derived, the gate is not part of the state.
                self.assertEqual(
                    [
                        key
                        for key in finetuned.state_dict()
                        if key.endswith("spin_mask")
                    ],
                    [],
                )
                expected = {
                    name: gate.clone() for name, gate in self._gates(finetuned).items()
                }
                self.assertTrue(expected, "the model declares no per-type spin gate")
                for name, gate in expected.items():
                    self.assertTrue(
                        bool((gate != 0).any()), f"{name} is all zero as built"
                    )

                # A checkpoint that still archives the gate -- written before it
                # became non-persistent -- must neither fail a strict load nor
                # override the built value.
                archived = dict(pretrained.state_dict())
                archived.update(
                    {name: torch.zeros_like(gate) for name, gate in expected.items()}
                )
                finetuned.load_state_dict(archived)
                for name, gate in self._gates(finetuned).items():
                    torch.testing.assert_close(gate, expected[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
