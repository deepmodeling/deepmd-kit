# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task-specific and shared fitting heads, restart, transfer and gradient parity."""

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
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

import deepmd.utils.random as dp_random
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
from deepmd.dpmodel.stats.samples import (
    make_stat_input,
)
from deepmd.dpmodel.train import (
    TrainEntrypointOptions,
)
from deepmd.pt_expt.entrypoints.main import (
    PTExptTrainEntrypoint,
    get_trainer,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train.checkpoint import (
    TrainingSource,
)
from deepmd.pt_expt.train.multi_task import (
    preprocess_shared_params,
)
from deepmd.pt_expt.train.training import (
    Trainer,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
    assert_compiled_training_matches_eager,
)
from .data_files import (
    WATER_DATA,
)

_energy_data_requirement = [
    DataRequirementItem("energy", ndof=1, atomic=False, must=False, high_prec=True),
    DataRequirementItem("force", ndof=3, atomic=True, must=False, high_prec=False),
    DataRequirementItem("virial", ndof=9, atomic=False, must=False, high_prec=False),
]

# ---------------------------------------------------------------------------
# Descriptor configs (small models for fast testing)
# ---------------------------------------------------------------------------
_descriptor_se_e2_a = {
    "type": "se_e2_a",
    "sel": [6, 12],
    "rcut_smth": 0.50,
    "rcut": 3.00,
    "neuron": [8, 16],
    "resnet_dt": False,
    "axis_neuron": 4,
    "type_one_side": True,
    "seed": 1,
}

_descriptor_dpa1 = {
    "type": "se_atten",
    "sel": 18,
    "rcut_smth": 0.5,
    "rcut": 3.0,
    "neuron": [8, 16],
    "axis_neuron": 4,
    "attn": 16,
    "attn_layer": 2,
    "attn_dotr": True,
    "attn_mask": False,
    "set_davg_zero": True,
    "type_one_side": True,
    "seed": 1,
}

_descriptor_dpa2 = {
    "type": "dpa2",
    "repinit": {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "nsel": 18,
        "neuron": [2, 4, 8],
        "axis_neuron": 4,
        "activation_function": "tanh",
    },
    "repformer": {
        "rcut": 3.0,
        "rcut_smth": 0.5,
        "nsel": 12,
        "nlayers": 2,
        "g1_dim": 8,
        "g2_dim": 5,
        "attn2_hidden": 3,
        "attn2_nhead": 1,
        "attn1_hidden": 5,
        "attn1_nhead": 1,
        "axis_neuron": 4,
        "update_h2": False,
        "update_g1_has_conv": True,
        "update_g1_has_grrg": True,
        "update_g1_has_drrd": True,
        "update_g1_has_attn": True,
        "update_g2_has_g1g1": True,
        "update_g2_has_attn": True,
        "attn2_has_gate": True,
    },
    "seed": 1,
    "add_tebd_to_repinit_out": False,
}

_descriptor_dpa3 = {
    "type": "dpa3",
    "repflow": {
        "n_dim": 8,
        "e_dim": 5,
        "a_dim": 4,
        "nlayers": 2,
        "e_rcut": 3.0,
        "e_rcut_smth": 0.5,
        "e_sel": 12,
        "a_rcut": 3.0,
        "a_rcut_smth": 0.5,
        "a_sel": 8,
        "axis_neuron": 4,
        "a_compress_rate": 1,
        "a_compress_e_rate": 2,
        "a_compress_use_split": True,
        "update_angle": True,
        "update_style": "res_residual",
        "update_residual": 0.1,
        "update_residual_init": "const",
        "smooth_edge_update": True,
    },
    "activation_function": "silut:10.0",
    "use_tebd_bias": False,
    "precision": "float32",
    "concat_output_tebd": False,
}

_fitting_net = {
    "neuron": [16, 16],
    "resnet_dt": True,
    "seed": 1,
}


def _make_multitask_config(
    descriptor: dict,
    data_dir: str = WATER_DATA,
    numb_steps: int = 1,
    share_fitting: bool = False,
) -> dict:
    """Build a multi-task config with the given descriptor."""
    type_map = ["O", "H"]
    fitting = deepcopy(_fitting_net)

    shared_dict: dict = {
        "my_type_map": type_map,
        "my_descriptor": deepcopy(descriptor),
    }

    if share_fitting:
        shared_fitting = deepcopy(fitting)
        shared_fitting["dim_case_embd"] = 2
        shared_dict["my_fitting"] = shared_fitting
        fitting_ref_1: dict | str = "my_fitting"
        fitting_ref_2: dict | str = "my_fitting"
    else:
        fitting_ref_1 = deepcopy(fitting)
        fitting_ref_2 = deepcopy(fitting)

    config = {
        "model": {
            "shared_dict": shared_dict,
            "model_dict": {
                "model_1": {
                    "type_map": "my_type_map",
                    "descriptor": "my_descriptor",
                    "fitting_net": fitting_ref_1,
                    "data_stat_nbatch": 1,
                },
                "model_2": {
                    "type_map": "my_type_map",
                    "descriptor": "my_descriptor",
                    "fitting_net": fitting_ref_2,
                    "data_stat_nbatch": 1,
                },
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss_dict": {
            "model_1": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
            "model_2": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
        },
        "training": {
            "model_prob": {
                "model_1": 0.5,
                "model_2": 0.5,
            },
            "data_dict": {
                "model_1": {
                    "stat_file": "./stat_files/model_1",
                    "training_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                    },
                    "validation_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                        "numb_btch": 1,
                    },
                },
                "model_2": {
                    "stat_file": "./stat_files/model_2",
                    "training_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                    },
                    "validation_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                        "numb_btch": 1,
                    },
                },
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": numb_steps,
        },
    }
    return config


class MultiTaskTrainTest:
    """Share one read-only pretraining run across independent consumers."""

    descriptor: dict
    share_fitting: bool
    mixed_types: bool

    @classmethod
    def setUpClass(cls) -> None:
        workdir = tempfile.TemporaryDirectory(prefix="pt_expt_mt_pretrain_")
        cls.addClassCleanup(workdir.cleanup)
        cls.checkpoint = os.path.join(workdir.name, "model.ckpt.pt")
        cls.curve = os.path.join(workdir.name, "lcurve.out")
        config = _make_multitask_config(
            cls.descriptor, share_fitting=cls.share_fitting, numb_steps=2
        )
        config["model"], cls.shared_links = preprocess_shared_params(config["model"])
        cls.config = normalize(
            update_deepmd_input(config, warning=False), multi_task=True
        )
        previous = os.getcwd()
        os.chdir(workdir.name)
        try:
            trainer = get_trainer(
                deepcopy(cls.config), shared_links=deepcopy(cls.shared_links)
            )
            trainer.run()
            cls.models = trainer.wrapper.model
            cls.addClassCleanup(delattr, cls, "models")
        finally:
            os.chdir(previous)

    def setUp(self) -> None:
        workdir = tempfile.TemporaryDirectory(prefix="pt_expt_mt_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)

    def test_multitask_train(self) -> None:
        """Check the learning curve and parameter sharing for both heads."""
        # --- lcurve.out format ---
        self.assertTrue(os.path.exists(self.curve), "lcurve.out not created")
        with open(self.curve) as f:
            lines = f.readlines()
        header_line = lines[0]
        header_cols = header_line.strip().lstrip("#").split()
        model_keys = list(self.config["training"]["model_prob"].keys())
        for mk in model_keys:
            cols_for_model = [c for c in header_cols if mk in c]
            self.assertGreater(
                len(cols_for_model), 0, f"No lcurve columns found for {mk}"
            )
        data_lines = [line for line in lines if not line.startswith("#")]
        self.assertGreater(len(data_lines), 0, "No data lines in lcurve.out")
        data_cols = data_lines[0].split()
        self.assertEqual(len(data_cols), len(header_cols))

        # --- model keys ---
        self.assertEqual(len(self.models), 2)
        self.assertIn("model_1", self.models)
        self.assertIn("model_2", self.models)

        # --- shared descriptor params are identical ---
        multi_state_dict = self.models.state_dict()
        for state_key in multi_state_dict:
            if "model_1" in state_key:
                partner_key = state_key.replace("model_1", "model_2")
                self.assertIn(partner_key, multi_state_dict)
            if "model_2" in state_key:
                partner_key = state_key.replace("model_2", "model_1")
                self.assertIn(partner_key, multi_state_dict)

            is_descriptor = "model_1.atomic_model.descriptor" in state_key
            is_shared_fitting = (
                self.share_fitting
                and "model_1.atomic_model.fitting_net" in state_key
                and "fitting_net.bias_atom_e" not in state_key
                and "fitting_net.case_embd" not in state_key
            )
            if is_descriptor or is_shared_fitting:
                partner_key = state_key.replace("model_1", "model_2")
                torch.testing.assert_close(
                    multi_state_dict[state_key],
                    multi_state_dict[partner_key],
                    msg=f"Shared param mismatch: {state_key}",
                )

        self.assertTrue(os.path.isfile(self.checkpoint), "Checkpoint not created")

        # --- case_embd verification (share_fitting only) ---
        # Verify that each branch's case_embd is a distinct one-hot vector
        # matching the alphabetical sort order, so the shared fitting net
        # can distinguish which training dataset is being used.
        if self.share_fitting:
            ce1 = self.models["model_1"].atomic_model.fitting_net.case_embd
            ce2 = self.models["model_2"].atomic_model.fitting_net.case_embd
            self.assertIsNotNone(ce1, "case_embd not set on model_1")
            self.assertIsNotNone(ce2, "case_embd not set on model_2")
            dim = ce1.shape[0]
            # Sorted keys: ["model_1", "model_2"] → indices 0, 1
            expected_eye = torch.eye(dim, dtype=ce1.dtype, device=ce1.device)
            torch.testing.assert_close(
                ce1,
                expected_eye[0],
                msg="model_1 case_embd should be one-hot index 0 (alphabetical order)",
            )
            torch.testing.assert_close(
                ce2,
                expected_eye[1],
                msg="model_2 case_embd should be one-hot index 1 (alphabetical order)",
            )
            # case_embd should NOT be shared in state_dict
            for state_key in multi_state_dict:
                if (
                    "model_1.atomic_model.fitting_net" in state_key
                    and "case_embd" in state_key
                ):
                    partner_key = state_key.replace("model_1", "model_2")
                    self.assertFalse(
                        torch.equal(
                            multi_state_dict[state_key],
                            multi_state_dict[partner_key],
                        ),
                        f"case_embd should NOT be shared: {state_key}",
                    )

    def test_multitask_finetune(self) -> None:
        """Train, then finetune with 4 branches from pretrained 2-branch model.

        For mixed_types descriptors, uses extended type_map ["O","H","B"] to test
        change_type_map + model_with_new_type_stat integration.  For non-mixed_types
        descriptors, uses same type_map ["O","H"].

        Builds a reference state_dict by manually replicating the trainer's
        finetune operations (load pretrained, change_type_map, weight copy) and
        verifies per-branch weight inheritance:
          - model_1: resume (ALL weights match reference)
          - model_2: finetune from model_2 (all except out_bias/out_std match)
          - model_3: finetune from model_2 as new head (cross-branch key remap)
          - model_4: random fitting (descriptor from pretrained, random fitting_net)
        """
        from deepmd.pt_expt.train.finetune import (
            get_finetune_rules,
        )

        ckpt_path = self.checkpoint
        # For mixed_types: extend type_map to ["O","H","B"], build
        # model_with_new_type_stat with computed stats, and apply
        # change_type_map on pretrained.
        # For non-mixed_types: use pretrained state directly (no extension).
        ft_type_map = ["O", "H", "B"] if self.mixed_types else ["O", "H"]

        state_dict_full = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        state_dict_ckpt = (
            state_dict_full["model"] if "model" in state_dict_full else state_dict_full
        )
        pretrained_model_params = state_dict_ckpt["_extra_state"]["model_params"]

        # Build pretrained wrapper (separate model per branch)
        pretrained_models = {}
        for pk in pretrained_model_params["model_dict"]:
            pretrained_models[pk] = get_model(
                deepcopy(pretrained_model_params["model_dict"][pk])
            ).to(DEVICE)
        pretrained_wrapper = ModelState(pretrained_models)
        pretrained_wrapper.load_state_dict(state_dict_ckpt)

        # Record pretrained state BEFORE change_type_map — used later to
        # verify O/H stats are inherited from pretrained, not recomputed.
        pretrained_oh_state = {
            k: v.clone() for k, v in pretrained_wrapper.model.state_dict().items()
        }

        if self.mixed_types:
            # Build a model with extended type_map and compute stats so that
            # the new type ("B", unseen in data) gets proper default stats
            # (davg=0, dstd=0.1) instead of the no-stat defaults (0/1).
            ref_model_params = deepcopy(
                pretrained_model_params["model_dict"]["model_1"]
            )
            ref_model_params["type_map"] = ft_type_map
            ref_model = get_model(ref_model_params).to(DEVICE)

            data_systems = process_systems([WATER_DATA])
            data = DeepmdDataSystem(
                systems=data_systems,
                batch_size=1,
                test_size=1,
                type_map=ft_type_map,
                trn_all_set=True,
            )
            data.add_data_requirements(_energy_data_requirement)
            ref_model.compute_or_load_stat(
                sampled_func=lambda: make_stat_input(data, 1),
                stat_file_path=None,
            )

            # Apply change_type_map on each pretrained branch
            for pk in pretrained_model_params["model_dict"]:
                pretrained_wrapper.model[pk].change_type_map(
                    ft_type_map,
                    model_with_new_type_stat=ref_model,
                )

        ref_state_dict = pretrained_wrapper.model.state_dict()

        # Configure two additional heads that inherit the second task data.
        finetune_config = _make_multitask_config(
            self.descriptor, share_fitting=self.share_fitting
        )
        if self.mixed_types:
            finetune_config["model"]["shared_dict"]["my_type_map"] = ft_type_map

        training = finetune_config["training"]
        for task in ("model_3", "model_4"):
            for branches in (
                finetune_config["model"]["model_dict"],
                finetune_config["loss_dict"],
                training["model_prob"],
                training["data_dict"],
            ):
                branches[task] = deepcopy(branches["model_2"])
            training["data_dict"][task]["stat_file"] = f"./stat_files/{task}"

        # Set finetune rules:
        # model_1: no finetune_head → resume from model_1 (resuming=True)
        # model_2: finetune_head="model_2" → finetune from model_2
        finetune_config["model"]["model_dict"]["model_2"]["finetune_head"] = "model_2"
        # model_3: finetune_head="model_2" → finetune from model_2 (new head)
        finetune_config["model"]["model_dict"]["model_3"]["finetune_head"] = "model_2"
        # model_4: no finetune_head, new name → random fitting

        finetune_config["training"]["numb_steps"] = 1
        finetune_config["training"]["save_freq"] = 1

        finetune_config["model"], shared_links_ft = preprocess_shared_params(
            finetune_config["model"]
        )
        source = TrainingSource.load(finetune_model=ckpt_path)
        finetune_config["model"], finetune_links = get_finetune_rules(
            source, finetune_config["model"]
        )
        finetune_config = update_deepmd_input(finetune_config, warning=False)
        finetune_config = normalize(finetune_config, multi_task=True)

        trainer_ft = get_trainer(
            deepcopy(finetune_config),
            source=source,
            shared_links=shared_links_ft,
            finetune_links=finetune_links,
        )

        ft_state_dict = trainer_ft.wrapper.model.state_dict()

        # When type_map is extended, type_embedding weights for the new type
        # are randomly initialized (np.random.default_rng) during
        # change_type_map; since reference and trainer build separate
        # pretrained wrappers, these random values differ — skip them.
        _skip_type_embed = self.mixed_types

        for state_key in ft_state_dict:
            if _skip_type_embed and "type_embedding" in state_key:
                continue
            if "model_1" in state_key:
                # model_1: resume — ALL weights match reference model_1
                torch.testing.assert_close(
                    ref_state_dict[state_key],
                    ft_state_dict[state_key],
                    msg=f"model_1 (resume) weight mismatch: {state_key}",
                )
            elif (
                "model_2" in state_key
                and "out_bias" not in state_key
                and "out_std" not in state_key
            ):
                # model_2: finetune — all except out_bias/out_std
                torch.testing.assert_close(
                    ref_state_dict[state_key],
                    ft_state_dict[state_key],
                    msg=f"model_2 (finetune) weight mismatch: {state_key}",
                )
            elif (
                "model_3" in state_key
                and "out_bias" not in state_key
                and "out_std" not in state_key
            ):
                # model_3: finetune from model_2 — cross-branch key remap
                ref_key = state_key.replace("model_3", "model_2")
                torch.testing.assert_close(
                    ref_state_dict[ref_key],
                    ft_state_dict[state_key],
                    msg=f"model_3 (finetune from model_2) weight mismatch: {state_key}",
                )
            elif (
                "model_4" in state_key
                and "fitting_net" not in state_key
                and "out_bias" not in state_key
                and "out_std" not in state_key
            ):
                # model_4: random fitting — descriptor from pretrained
                # (RANDOM + from_multitask uses first pretrained key = model_1;
                # since descriptors are shared, model_1 == model_2 in pretrained)
                ref_key = state_key.replace("model_4", "model_2")
                torch.testing.assert_close(
                    ref_state_dict[ref_key],
                    ft_state_dict[state_key],
                    msg=f"model_4 (random fitting) descriptor mismatch: {state_key}",
                )

        # Verify O/H descriptor stats are inherited from pretrained
        # (not recomputed from finetune data).
        # For mixed_types: pretrained has shape [2,...] (O,H); finetuned has
        # shape [3,...] (O,H,B). The first 2 entries must match pretrained.
        # For non-mixed_types: shapes are identical, already fully checked above.
        _STAT_SUFFIXES = ("mean", "stddev", "davg", "dstd")
        if self.mixed_types:
            n_old = len(["O", "H"])
            n_new = len(ft_type_map)
            checked_count = 0
            for key in ft_state_dict:
                if not any(key.endswith(s) for s in _STAT_SUFFIXES):
                    continue
                # Use model_1 (all branches share descriptor after share_params)
                if "model_1" not in key:
                    continue
                pre_key = key  # same key in pretrained_oh_state
                if pre_key not in pretrained_oh_state:
                    continue
                pre_val = pretrained_oh_state[pre_key]
                ft_val = ft_state_dict[key]
                # Find the type axis (size grew from n_old to n_new)
                for ax in range(pre_val.ndim):
                    if pre_val.shape[ax] == n_old and ft_val.shape[ax] == n_new:
                        for ti, tname in enumerate(["O", "H"]):
                            torch.testing.assert_close(
                                ft_val.select(ax, ti),
                                pre_val.select(ax, ti),
                                msg=(
                                    f"{tname} stat not inherited from pretrained: {key}"
                                ),
                            )
                        checked_count += 1
                        break
            self.assertGreater(
                checked_count,
                0,
                "No descriptor stat keys found for O/H inheritance check",
            )

        # Verify case_embd inheritance for shared fitting.
        # Pretrained branches keep their case_embd (dataset correspondence).
        # New branches (model_3 finetune from model_2, model_4 random) get
        # case_embd from the weight copy: model_3 copies model_2's, model_4
        # keeps target default (zeros since set_case_embd is skipped on finetune).
        if self.share_fitting:

            def _get_case_embd(mk):
                return trainer_ft.wrapper.model[mk].atomic_model.fitting_net.case_embd

            ce1 = _get_case_embd("model_1")
            ce2 = _get_case_embd("model_2")
            ce3 = _get_case_embd("model_3")
            ce4 = _get_case_embd("model_4")
            # Pretrained had sorted keys ["model_1","model_2"] → one-hot [1,0], [0,1]
            dim = ce1.shape[0]
            expected_eye = torch.eye(dim, dtype=ce1.dtype, device=ce1.device)
            # model_1 (resume): inherits pretrained model_1's case_embd
            torch.testing.assert_close(
                ce1,
                expected_eye[0],
                msg="model_1 case_embd should match pretrained model_1",
            )
            # model_2 (finetune from model_2): inherits pretrained model_2's case_embd
            torch.testing.assert_close(
                ce2,
                expected_eye[1],
                msg="model_2 case_embd should match pretrained model_2",
            )
            # model_3 (finetune from model_2): weight copy from model_2
            torch.testing.assert_close(
                ce3,
                expected_eye[1],
                msg="model_3 case_embd should match pretrained model_2 (finetune source)",
            )
            # model_4 (random fitting): target default (zeros, set_case_embd skipped)
            torch.testing.assert_close(
                ce4,
                torch.zeros_like(ce4),
                msg="model_4 case_embd should be zeros (random fitting, no re-init on finetune)",
            )

        trainer_ft.run()
        self.assertTrue(Path("model.ckpt-1.pt").is_file())

    def test_multitask_restart(self) -> None:
        """Resume both heads and publish the next checkpoint."""
        config = deepcopy(self.config)
        config["training"].update(numb_steps=4, save_freq=4)
        trainer = get_trainer(
            config,
            restart_model=self.checkpoint,
            shared_links=deepcopy(self.shared_links),
        )
        self.assertEqual(trainer.start_step, 2)
        trainer.run()
        self.assertTrue(Path("model.ckpt-4.pt").is_file())


class TestMultiTaskSeA(MultiTaskTrainTest, unittest.TestCase):
    """Independent fitting networks with a shared SE-A descriptor."""

    descriptor = _descriptor_se_e2_a
    share_fitting = False
    mixed_types = False

    def test_restart_parameter_identity(self) -> None:
        """Equal-sized optimizer slots cannot move to another layer or task."""
        config = _make_multitask_config(self.descriptor)
        branches = config["model"]["model_dict"]
        training = config["training"]
        for group in (branches, config["loss_dict"], training["data_dict"]):
            group["model_3"] = deepcopy(group["model_1"])
        training["data_dict"]["model_3"].pop("stat_file")
        training["model_prob"] = dict.fromkeys(branches, 1 / 3)
        branches["model_2"]["descriptor"] = deepcopy(self.descriptor)
        branches["model_1"]["fitting_net"].update(
            neuron=[16, 16, 16], trainable=[False, True, False, True]
        )
        script = deepcopy(config)
        config["model"], links = preprocess_shared_params(config["model"])
        config = normalize(update_deepmd_input(config, warning=False), multi_task=True)
        get_trainer(deepcopy(config), shared_links=links).run()

        state = torch.load("model.ckpt.pt", map_location="cpu", weights_only=True)
        state.pop("optimizer_parameters")
        state["model"]["_extra_state"].pop("shared_links")
        torch.save(state, "legacy.pt")

        # Expanded checkpoints without link metadata rely on the original
        # component references to reconstruct the shared parameter identities.
        entry = PTExptTrainEntrypoint()
        entry.preprocess_config(
            script,
            TrainEntrypointOptions(
                input_file="input.json",
                init_model="legacy.pt",
                use_pretrain_script=True,
            ),
        )
        initialized = get_trainer(
            deepcopy(config), source=entry.source, shared_links=entry.shared_links
        )
        owner = initialized.models["model_1"].get_descriptor()
        other = initialized.models["model_3"].get_descriptor()
        self.assertIs(next(owner.parameters()), next(other.parameters()))
        initialized._close_data_systems()

        # The frozen layer moves between two square matrices of equal width.
        frozen = deepcopy(config)
        fitting = frozen["model"]["model_dict"]["model_1"]["fitting_net"]
        fitting["trainable"] = [False, False, True, True]
        # Binding model_3 to model_2 leaves even the unique parameter names intact.
        rebound = deepcopy(links)
        rebound["my_descriptor"]["links"][0]["model_key"] = "model_2"
        for path in ("model.ckpt.pt", "legacy.pt"):
            resumed = get_trainer(
                deepcopy(config), restart_model=path, shared_links=links
            )
            self.assertEqual(resumed.start_step, 1)
            resumed._close_data_systems()
            for model, sharing in ((frozen, links), (config, rebound)):
                with self.assertRaisesRegex(ValueError, "optimizer parameter"):
                    get_trainer(
                        deepcopy(model), restart_model=path, shared_links=sharing
                    )

    def test_multitask_finetune_model_params(self) -> None:
        """Pretrained settings may replace the cutoff but preserve trainability."""
        from deepmd.pt_expt.train.finetune import (
            get_finetune_rules,
        )

        config = _make_multitask_config(self.descriptor)
        config["model"]["model_dict"]["model_2"]["finetune_head"] = "model_2"
        config["model"]["shared_dict"]["my_descriptor"].update(
            rcut_smth=0.75, trainable=False
        )
        model, _ = preprocess_shared_params(config["model"])
        source = TrainingSource.load(finetune_model=self.checkpoint)
        for inherit in (False, True):
            with self.subTest(change_model_params=inherit):
                resolved, links = get_finetune_rules(
                    source, deepcopy(model), change_model_params=inherit
                )
                for task, branch in resolved["model_dict"].items():
                    descriptor = branch["descriptor"]
                    self.assertEqual(
                        descriptor["rcut_smth"],
                        self.descriptor["rcut_smth"] if inherit else 0.75,
                    )
                    self.assertFalse(descriptor["trainable"])
                    self.assertEqual(links[task].get_finetune_tmap(), ["O", "H"])
                self.assertTrue(links["model_1"].resuming)
                self.assertFalse(links["model_2"].resuming)

    def test_multitask_finetune_from_single_task(self) -> None:
        """Transfer one head with either shared or independent fitting weights."""
        from deepmd.pt_expt.train.finetune import (
            get_finetune_rules,
        )

        # The same two frames have different condition means in the two tasks.
        finetune_config = _make_multitask_config(self.descriptor, share_fitting=True)
        fitting = finetune_config["model"]["shared_dict"]["my_fitting"]
        fitting.update(numb_fparam=1, numb_aparam=1)
        tasks = finetune_config["training"]["data_dict"]
        water = Path(WATER_DATA)
        natoms = np.loadtxt(water / "type.raw").size
        for offset, (key, task) in enumerate(tasks.items()):
            data = Path(key) / "set.000"
            data.mkdir(parents=True)
            for name in ("type.raw", "type_map.raw"):
                shutil.copyfile(water / name, data.parent / name)
            for name in ("box.npy", "coord.npy", "energy.npy", "force.npy"):
                np.save(data / name, np.load(water / "set.000" / name)[:2])
            condition = np.array([[1.0], [5.0]]) - 2.0 * offset
            np.save(data / "fparam.npy", condition)
            np.save(
                data / "aparam.npy", np.repeat(2.0 * condition + 1.0, natoms, axis=1)
            )
            for split in ("training_data", "validation_data"):
                task[split].update(systems=[key], batch_size=2)

        # Phase 1: train single-task model (2 steps)
        single_config = {
            "model": {
                "type_map": ["O", "H"],
                "descriptor": deepcopy(self.descriptor),
                "fitting_net": deepcopy(fitting),
                "data_stat_nbatch": 1,
            },
            "learning_rate": deepcopy(finetune_config["learning_rate"]),
            "loss": deepcopy(finetune_config["loss_dict"]["model_1"]),
            "training": {
                "training_data": deepcopy(tasks["model_1"]["training_data"]),
                "validation_data": deepcopy(tasks["model_1"]["validation_data"]),
                "numb_steps": 2,
                "seed": 10,
                "disp_file": "lcurve.out",
                "disp_freq": 1,
                "save_freq": 2,
            },
        }
        single_config = update_deepmd_input(single_config, warning=False)
        single_config = normalize(single_config, multi_task=False)
        trainer_st = get_trainer(single_config)
        trainer_st.run()

        ckpt_path = os.path.join(os.getcwd(), "model.ckpt.pt")
        self.assertTrue(os.path.exists(ckpt_path), "Single-task checkpoint not created")

        # Phase 2: build reference state_dict from single-task checkpoint
        state_dict_full = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        state_dict_ckpt = (
            state_dict_full["model"] if "model" in state_dict_full else state_dict_full
        )
        pretrained_model_params = state_dict_ckpt["_extra_state"]["model_params"]

        # Single-task pretrained → wrap as {"Default": model}
        ref_model = get_model(deepcopy(pretrained_model_params)).to(DEVICE)
        pretrained_wrapper = ModelState(ref_model)
        pretrained_wrapper.load_state_dict(state_dict_ckpt)
        ref_state_dict = pretrained_wrapper.model.state_dict()

        # Phase 3: model_1 inherits Default and model_2 implicitly selects RANDOM.
        finetune_config["model"]["model_dict"]["model_1"]["finetune_head"] = "Default"

        finetune_config["model"], shared_links_ft = preprocess_shared_params(
            finetune_config["model"]
        )
        source = TrainingSource.load(finetune_model=ckpt_path)
        finetune_config["model"], finetune_links = get_finetune_rules(
            source, finetune_config["model"]
        )
        finetune_config = update_deepmd_input(finetune_config, warning=False)
        finetune_config = normalize(finetune_config, multi_task=True)

        # The single-task source owns the zero code. A new task sharing its
        # fitting network must use a different code.
        shared_config = deepcopy(finetune_config)
        shared_config["training"]["save_ckpt"] = "shared.ckpt"
        shared = get_trainer(
            deepcopy(shared_config),
            source=source,
            shared_links=shared_links_ft,
            finetune_links=finetune_links,
        )
        inherited = shared.models["model_1"].get_fitting_net()
        fresh = shared.models["model_2"].get_fitting_net()
        self.assertIs(inherited.nets, fresh.nets)
        self.assertEqual(inherited.case_embd.tolist(), [0, 0])
        self.assertEqual(fresh.case_embd.tolist(), [1, 0])
        for name in ("fparam_avg", "fparam_inv_std", "aparam_avg", "aparam_inv_std"):
            self.assertIs(getattr(inherited, name), getattr(fresh, name))
            torch.testing.assert_close(
                getattr(inherited, name), getattr(ref_model.get_fitting_net(), name)
            )

        shared.run()
        restarted = get_trainer(shared_config, restart_model="shared.ckpt-1.pt")
        self.addCleanup(restarted._close_data_systems)
        for key, model in shared.models.items():
            torch.testing.assert_close(
                restarted.models[key].state_dict(), model.state_dict(), rtol=0, atol=0
            )

        # Phase 4: verify weight inheritance with only the descriptor shared.
        trainer_ft = get_trainer(
            deepcopy(finetune_config),
            source=source,
            shared_links={"my_descriptor": shared_links_ft["my_descriptor"]},
            finetune_links=finetune_links,
        )
        independent = trainer_ft.models["model_2"].get_fitting_net()
        self.assertEqual(independent.fparam_avg.tolist(), [1.0])
        self.assertEqual(independent.aparam_avg.tolist(), [3.0])
        ft_state_dict = trainer_ft.wrapper.model.state_dict()

        for state_key in ft_state_dict:
            if "model_1" in state_key:
                # model_1: finetune from "Default" — all except out_bias/out_std
                if "out_bias" in state_key or "out_std" in state_key:
                    continue
                ref_key = state_key.replace("model_1", "Default")
                self.assertIn(ref_key, ref_state_dict, f"Missing ref key: {ref_key}")
                torch.testing.assert_close(
                    ref_state_dict[ref_key],
                    ft_state_dict[state_key],
                    msg=f"model_1 (from Default) weight mismatch: {state_key}",
                )
            elif "model_2" in state_key:
                if "out_bias" in state_key or "out_std" in state_key:
                    continue
                ref_key = state_key.replace("model_2", "Default")
                if ".descriptor." in state_key:
                    # Descriptor from pretrained (RANDOM uses first pretrained key)
                    self.assertIn(
                        ref_key, ref_state_dict, f"Missing ref key: {ref_key}"
                    )
                    torch.testing.assert_close(
                        ref_state_dict[ref_key],
                        ft_state_dict[state_key],
                        msg=f"model_2 (RANDOM) descriptor mismatch: {state_key}",
                    )

        # model_2 fitting NN weights (networks.*) should differ (random init)
        fitting_nn_mismatch = 0
        for state_key in ft_state_dict:
            if (
                "model_2" in state_key
                and ".fitting_net." in state_key
                and "networks" in state_key
            ):
                ref_key = state_key.replace("model_2", "Default")
                if ref_key in ref_state_dict and not torch.equal(
                    ref_state_dict[ref_key], ft_state_dict[state_key]
                ):
                    fitting_nn_mismatch += 1
        self.assertGreater(
            fitting_nn_mismatch,
            0,
            "model_2 fitting NN weights should differ from pretrained (random init)",
        )
        trainer_ft.run()
        self.assertTrue(Path("model.ckpt-1.pt").is_file())


class TestMultiTaskDPA3ShareFit(MultiTaskTrainTest, unittest.TestCase):
    """A mixed-type descriptor and a shared fitting network with case embeddings."""

    descriptor = _descriptor_dpa3
    share_fitting = True
    mixed_types = True

    def test_freeze_head(self) -> None:
        """Export a trained head and reject missing or invalid head selections."""
        from deepmd.pt_expt.entrypoints.main import (
            freeze,
        )
        from deepmd.pt_expt.export.serialization import (
            serialize_from_file,
        )
        from deepmd.pt_expt.model import (
            BaseModel,
        )

        checkpoint = self.checkpoint
        output = "frozen_model_1.pte"
        freeze(model=checkpoint, output=output, head="model_1")
        self.assertTrue(os.path.exists(output), "Frozen model not created")
        data = serialize_from_file(output)
        self.assertIn("model", data)
        self.assertIsInstance(BaseModel.deserialize(data["model"]), torch.nn.Module)
        with self.assertRaises(ValueError, msg="Should require --head"):
            freeze(model=checkpoint, output="frozen.pte", head=None)
        with self.assertRaises(ValueError, msg="Should reject invalid head"):
            freeze(model=checkpoint, output="frozen.pte", head="nonexistent")


@pytest.mark.parametrize(
    "descriptor",
    [_descriptor_dpa1, _descriptor_dpa2, _descriptor_dpa3],
    ids=["dpa1", "dpa2", "dpa3"],
)
def test_change_type_map_stat(descriptor: dict) -> None:
    """Preserve O/H statistics and initialize the new type with or without data."""
    config = _make_multitask_config(descriptor)
    config["model"], _ = preprocess_shared_params(config["model"])
    config = normalize(update_deepmd_input(config, warning=False), multi_task=True)
    model_config = config["model"]["model_dict"]["model_1"]

    def model_with_stats(type_map: list[str]) -> torch.nn.Module:
        params = deepcopy(model_config)
        params["type_map"] = type_map
        model = get_model(params).to(DEVICE)
        data = DeepmdDataSystem(
            systems=process_systems([WATER_DATA]),
            batch_size=1,
            test_size=1,
            type_map=type_map,
            trn_all_set=True,
        )
        data.add_data_requirements(_energy_data_requirement)
        model.compute_or_load_stat(
            sampled_func=lambda: make_stat_input(data, 1), stat_file_path=None
        )
        return model

    old_types = ["O", "H"]
    new_types = [*old_types, "B"]
    source = model_with_stats(old_types)
    extended = model_with_stats(new_types)
    suffixes = ("mean", "stddev", "davg", "dstd", "out_bias", "out_std")
    for reference in (None, extended):
        model = deepcopy(source)
        model.change_type_map(new_types, model_with_new_type_stat=reference)
        after = model.state_dict()
        checked = 0
        for key, old in source.state_dict().items():
            if not key.endswith(suffixes) or old.shape == after[key].shape:
                continue
            new = after[key]
            (axis,) = [
                i
                for i, size in enumerate(old.shape)
                if size == len(old_types) and new.shape[i] == len(new_types)
            ]
            torch.testing.assert_close(
                new.narrow(axis, 0, len(old_types)), old, msg=key
            )
            added = new.select(axis, len(old_types))
            if reference is None:
                is_std = key.endswith(("stddev", "dstd", "out_std"))
                expected = torch.ones_like(added) if is_std else torch.zeros_like(added)
                torch.testing.assert_close(added, expected, msg=key)
            elif key.endswith(("stddev", "dstd")):
                # The water data have no B atoms. The reference still supplies
                # a descriptor scale for an unobserved type.
                expected = reference.state_dict()[key].select(axis, len(old_types))
                assert not torch.allclose(added, torch.ones_like(added)), key
                torch.testing.assert_close(added, expected, msg=key)
            checked += 1
        assert checked > 0


class TestMultiTaskEpochSchedule(unittest.TestCase):
    """Test the run length and task weights derived from num_epoch_dict."""

    @classmethod
    def setUpClass(cls) -> None:
        # Both tasks read the same system one frame per batch, so their epoch
        # lengths are equal to its frame count.
        cls.epoch_length = np.load(
            os.path.join(WATER_DATA, "set.000", "coord.npy")
        ).shape[0]

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="pt_expt_mt_epoch_")
        self._old_cwd = os.getcwd()
        os.chdir(self.tmpdir)

    def tearDown(self) -> None:
        os.chdir(self._old_cwd)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_steps_and_prob_follow_epoch_targets(self) -> None:
        config = _make_multitask_config(_descriptor_se_e2_a)
        del config["training"]["numb_steps"]
        del config["training"]["model_prob"]
        config["training"]["num_epoch_dict"] = {"model_1": 1.0, "model_2": 3.0}
        config["model"], shared_links = preprocess_shared_params(config["model"])
        config = update_deepmd_input(config, warning=False)
        config = normalize(config, multi_task=True)

        trainer = get_trainer(deepcopy(config), shared_links=shared_links)

        self.assertEqual(trainer.num_steps, 4 * self.epoch_length)
        np.testing.assert_allclose(trainer.model_prob, [0.25, 0.75])


@REQUIRES_SUPPORTED_COMPILE
@pytest.mark.parametrize("share_fitting", [False, True])
def test_compile_multitask_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, share_fitting: bool
) -> None:
    """Compare both heads against eager training, including task-local buffers."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(
        _descriptor_se_e2_a,
        share_fitting=share_fitting,
        numb_steps=6 if share_fitting else 2,
    )
    for loss in config["loss_dict"].values():
        loss.update(
            start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
        )

    tasks = config["training"]["data_dict"]
    if share_fitting:
        # The first batch size coincides with dim_case_embd. The shared
        # trace must broadcast each task's own code at both batch sizes.
        for index, (key, task) in enumerate(tasks.items(), start=1):
            systems = [f"{key}_6", f"{key}_4"]
            for offset, natoms in enumerate((6, 4), start=1):
                _generate_random_data_dir(
                    systems[offset - 1],
                    atom_types=[i % 2 for i in range(natoms)],
                    nframes=4,
                    seed=10 * index + offset,
                )
            task["training_data"].update(systems=systems, batch_size=[2, 3])
            task["validation_data"]["systems"] = systems[:1]
        sequence = [(0, 2, 6), (1, 3, 4), (0, 2, 6)]
    else:
        sequence = [(0, 1, np.loadtxt(Path(WATER_DATA) / "type.raw").size)]

    config["model"], links = preprocess_shared_params(config["model"])
    config = normalize(update_deepmd_input(config, warning=False), multi_task=True)
    eager = get_trainer(deepcopy(config), shared_links=deepcopy(links))
    config["training"]["enable_compile"] = True
    compiled = get_trainer(config, shared_links=links)
    compiled.wrapper.load_state_dict(eager.wrapper.state_dict())
    executors = compiled.wrapper.executors
    shared_cache = executors["model_1"]._graphs is executors["model_2"]._graphs
    assert shared_cache == share_fitting
    if share_fitting:
        for model in compiled.models.values():
            assert model.get_fitting_net().case_embd.shape == (2,)

    for system, nframes, natoms in sequence:
        for key in tasks:
            with patch.object(dp_random, "choice", return_value=system):
                inputs, labels = eager.get_data(is_train=True, task_key=key)
            assert inputs["atype"].shape == (nframes, natoms)
            assert not labels["find_virial"] and not labels["find_atom_ener"]
            assert_compiled_training_matches_eager(
                compiled, eager, inputs, labels, task_key=key
            )
            assert len(executors[key]._graphs) == 1
            eager._optimizer_step()
            compiled._optimizer_step()


# ---------------------------------------------------------------------------
# Gradient accumulation test helpers
# ---------------------------------------------------------------------------


def _generate_random_data_dir(
    path: str,
    atom_types: list[int],
    nframes: int,
    seed: int,
    nfparam: int = 0,
    naparam: int = 0,
) -> None:
    """Create a minimal deepmd data directory with random data."""
    rng = np.random.RandomState(seed)
    natoms = len(atom_types)
    os.makedirs(os.path.join(path, "set.000"), exist_ok=True)

    # type.raw
    with open(os.path.join(path, "type.raw"), "w") as f:
        for t in atom_types:
            f.write(f"{t}\n")

    # Keep neighbors inside the 3 Å cutoff even for the four-atom systems.
    box_length = 6.5
    box = np.tile((np.eye(3) * box_length).flatten(), (nframes, 1))
    np.save(os.path.join(path, "set.000", "box.npy"), box)

    # coord
    coord = rng.random((nframes, natoms * 3)) * box_length
    np.save(os.path.join(path, "set.000", "coord.npy"), coord)

    # energy
    energy = rng.random((nframes,))
    np.save(os.path.join(path, "set.000", "energy.npy"), energy)

    # force
    force = rng.random((nframes, natoms * 3))
    np.save(os.path.join(path, "set.000", "force.npy"), force)

    # fparam (frame parameters)
    if nfparam > 0:
        fparam = rng.random((nframes, nfparam))
        np.save(os.path.join(path, "set.000", "fparam.npy"), fparam)

    # aparam (atomic parameters)
    if naparam > 0:
        aparam = rng.random((nframes, natoms * naparam))
        np.save(os.path.join(path, "set.000", "aparam.npy"), aparam)


def _gradients_at_fixed_weights(
    trainer: Trainer,
) -> list[dict[str, dict[str, torch.Tensor]]]:
    """Record each backward pass without advancing weights or the LR schedule."""
    modules = {key: model.get_fitting_net() for key, model in trainer.models.items()}
    modules["descriptor"] = next(iter(trainer.models.values())).get_descriptor()
    steps = []

    def record() -> bool:
        steps.append(
            {
                key: {
                    name: param.grad.detach().clone()
                    for name, param in module.named_parameters()
                    if param.grad is not None
                }
                for key, module in modules.items()
            }
        )
        return False

    with patch.object(trainer, "_optimizer_step", side_effect=record):
        trainer.run()
    return steps


@pytest.mark.usefixtures("deterministic_reductions")
def test_gradient_accumulation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match each head and the summed shared gradients to single-task runs."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(_descriptor_dpa3, numb_steps=2)
    config["model"]["shared_dict"]["my_type_map"] = ["O", "H", "C"]
    config["learning_rate"]["stop_lr"] = config["learning_rate"]["start_lr"]
    tasks = config["training"]["data_dict"]
    systems = [([0, 0, 1, 1, 1, 2], 42), ([0, 1, 1, 2, 2, 2, 2], 137)]
    for index, (key, (types, seed)) in enumerate(zip(tasks, systems, strict=True)):
        path = str(tmp_path / key)
        _generate_random_data_dir(
            path, atom_types=types, nframes=1, seed=seed, nfparam=2, naparam=3
        )
        for split in ("training_data", "validation_data"):
            tasks[key][split]["systems"] = [path]
        fitting = config["model"]["model_dict"][key]["fitting_net"]
        fitting.update(seed=index + 1, numb_fparam=2, numb_aparam=3)

    config["model"], links = preprocess_shared_params(config["model"])
    multi = get_trainer(
        normalize(
            update_deepmd_input(deepcopy(config), warning=False), multi_task=True
        ),
        shared_links=links,
    )
    first, second = (model.get_descriptor() for model in multi.models.values())
    for p, q in zip(first.parameters(), second.parameters(), strict=True):
        assert p.data_ptr() == q.data_ptr()
    with patch.object(
        multi, "select_task", side_effect=[multi.training_tasks[key] for key in tasks]
    ):
        actual = _gradients_at_fixed_weights(multi)

    expected = []
    for key, step in zip(tasks, actual, strict=True):
        # Copy the branch's statistics as well as its parameters so the
        # single-task loss sees exactly the same normalization.
        workdir = tmp_path / f"single_{key}"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        single_config = {
            "model": deepcopy(config["model"]["model_dict"][key]),
            "learning_rate": deepcopy(config["learning_rate"]),
            "loss": deepcopy(config["loss_dict"][key]),
            "training": {
                "training_data": deepcopy(tasks[key]["training_data"]),
                "validation_data": deepcopy(tasks[key]["validation_data"]),
                "numb_steps": 1,
                "seed": 10,
            },
        }
        single = get_trainer(
            normalize(update_deepmd_input(single_config, warning=False))
        )
        single.models["Default"].load_state_dict(multi.models[key].state_dict())
        (reference,) = _gradients_at_fixed_weights(single)
        expected.append(reference["descriptor"])
        assert any(g.any() for g in reference["descriptor"].values())
        assert any(g.any() for g in reference["Default"].values())
        assert all(not step[other] for other in tasks if other != key)
        torch.testing.assert_close(
            step["descriptor"], reference["descriptor"], atol=1e-10, rtol=1e-10
        )
        torch.testing.assert_close(
            step[key], reference["Default"], atol=1e-10, rtol=1e-10
        )

    for name in expected[0]:
        torch.testing.assert_close(
            actual[0]["descriptor"][name] + actual[1]["descriptor"][name],
            expected[0][name] + expected[1][name],
            atol=1e-10,
            rtol=1e-10,
            msg=f"Shared descriptor gradient sum mismatch: {name}",
        )


@pytest.mark.usefixtures("deterministic_reductions")
def test_shared_potential_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume a curvature update on the potential trained by the energy task."""
    from .test_data_progress_restart import (
        _assert_records_equal,
        _record_training,
        _write_lmdb,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / "data.lmdb"
    _write_lmdb(path, mixed=True, periodic=False)
    config = _make_multitask_config(
        {"type": "dpa4c", "channels": 8, "precision": "float64", "seed": 17},
        numb_steps=2,
        share_fitting=True,
    )
    shared = config["model"]["shared_dict"]
    shared["my_fitting"].pop("dim_case_embd")
    shared["interaction"] = {
        "type": "latent_charge",
        "charge_net": {"neuron": [8, 8], "seed": 23},
        "charge_constraint": {"source": "neutral"},
    }
    config["model"]["long_range"] = "interaction"
    config["loss_dict"]["model_2"].update(
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
        hvp={"num_probes": 2},
    )
    training = config["training"]
    training.update(seed=19, save_freq=1)
    for task in training["data_dict"].values():
        task.pop("validation_data")
        task["training_data"] = {"systems": str(path), "batch_size": "mix:7"}

    config["model"], links = preprocess_shared_params(config["model"])
    config = normalize(update_deepmd_input(config, warning=False), multi_task=True)
    trainer = get_trainer(deepcopy(config), shared_links=links)
    records = _record_training(trainer)
    assert [key for key, *_ in records] == ["model_1", "model_2"]
    resumed = get_trainer(config, restart_model="model.ckpt-1.pt")
    _assert_records_equal(records[1:], _record_training(resumed))
    for run in (trainer, resumed):
        energy, curvature = run.models.values()
        assert set(energy.parameters()) == set(curvature.parameters())
        gradient = energy.atomic_model.long_range.kernel.log_alpha.grad
        assert gradient is not None and gradient.abs() > 0
    torch.testing.assert_close(
        trainer.models["model_1"].state_dict(), resumed.models["model_1"].state_dict()
    )
    torch.testing.assert_close(
        trainer.optimizer.state_dict()["state"], resumed.optimizer.state_dict()["state"]
    )


if __name__ == "__main__":
    unittest.main()
