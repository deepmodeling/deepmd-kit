# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    MagicMock,
    patch,
)

import lmdb
import msgpack
import numpy as np
import torch
from dargs.dargs import (
    ArgumentValueError,
)

from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils.env import (
    DEVICE,
)
from deepmd.pt.utils.lmdb_dataset import (
    LmdbDataset,
)
from deepmd.pt_expt.train.validation import (
    BEST_METRIC_NAME_INFO_KEY,
    TOPK_RECORDS_INFO_KEY,
    FullValidationResult,
    FullValidator,
    resolve_full_validation_start_step,
)
from deepmd.utils.argcheck import (
    is_valid_full_validation_metric,
    normalize,
)
from deepmd.utils.data import (
    DataRequirementItem,
    DeepmdData,
)
from deepmd.utils.eval_metrics import (
    FULL_VALIDATION_PROFILES,
    SPIN_FULL_VALIDATION_PROFILE,
    compute_full_validation_energy_metrics,
    compute_full_validation_spin_metrics,
)

from .model.test_permutation import (
    model_se_e2_a,
    model_spin,
)


class _DummyValidationData:
    def __init__(self) -> None:
        self.systems = []


class _DummyModel(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def get_dim_fparam(self) -> int:
        return 0

    def get_dim_aparam(self) -> int:
        return 0


class _LmdbDatasetWithoutTypeMap:
    lmdb_path = "missing-type-map.lmdb"


def _make_lmdb_frame(natoms: int, seed: int) -> dict:
    """Create one synthetic LMDB frame for full-validation tests."""
    rng = np.random.RandomState(seed)
    n_type0 = max(1, natoms // 3)
    n_type1 = natoms - n_type0
    atype = np.array([0] * n_type0 + [1] * n_type1, dtype=np.int64)
    return {
        "atom_names": ["O", "H"],
        "atom_numbs": [
            {
                "type": "<i8",
                "shape": (1,),
                "data": np.array([n_type0], dtype=np.int64).tobytes(),
            },
            {
                "type": "<i8",
                "shape": (1,),
                "data": np.array([n_type1], dtype=np.int64).tobytes(),
            },
        ],
        "atom_types": {
            "type": "<i8",
            "shape": (natoms,),
            "data": atype.tobytes(),
        },
        "coords": {
            "type": "<f8",
            "shape": (natoms, 3),
            "data": rng.randn(natoms, 3).astype(np.float64).tobytes(),
        },
        "cells": {
            "type": "<f8",
            "shape": (3, 3),
            "data": (np.eye(3) * 10.0).astype(np.float64).tobytes(),
        },
        "energies": {
            "type": "<f8",
            "shape": (1,),
            "data": rng.randn(1).astype(np.float64).tobytes(),
        },
        "forces": {
            "type": "<f8",
            "shape": (natoms, 3),
            "data": rng.randn(natoms, 3).astype(np.float64).tobytes(),
        },
    }


def _create_mixed_nloc_lmdb(path: str) -> str:
    """Create a mixed-nloc LMDB dataset with 6, 9, and 12-atom frames."""
    frame_specs = [(6, 4), (9, 4), (12, 2)]
    total_frames = sum(count for _, count in frame_specs)
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        metadata = {
            "nframes": total_frames,
            "frame_idx_fmt": "012d",
            "type_map": ["O", "H"],
            "system_info": {
                "natoms": [2, 4],
                "formula": "mixed",
            },
        }
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        frame_idx = 0
        for natoms, count in frame_specs:
            for _ in range(count):
                txn.put(
                    format(frame_idx, "012d").encode(),
                    msgpack.packb(
                        _make_lmdb_frame(natoms=natoms, seed=frame_idx),
                        use_bin_type=True,
                    ),
                )
                frame_idx += 1
    env.close()
    return path


def _create_partially_labeled_lmdb(path: str) -> str:
    """Create same-nloc validation frames with complementary labels."""
    nframes = 4
    natoms = 6
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        metadata = {
            "nframes": nframes,
            "frame_idx_fmt": "012d",
            "type_map": ["O", "H"],
            "system_info": {"natoms": [2, 4]},
            "frame_nlocs": [natoms] * nframes,
        }
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for frame_idx in range(nframes):
            frame = _make_lmdb_frame(natoms=natoms, seed=frame_idx)
            if frame_idx % 2 == 0:
                frame.pop("forces")
                frame["energies"]["data"] = np.array([2.0], dtype=np.float64).tobytes()
            else:
                frame.pop("energies")
                frame["forces"]["data"] = np.ones(
                    (natoms, 3), dtype=np.float64
                ).tobytes()
            txn.put(
                format(frame_idx, "012d").encode(),
                msgpack.packb(frame, use_bin_type=True),
            )
    env.close()
    return path


def _create_mixed_nloc_partially_labeled_lmdb(path: str) -> str:
    """Create frames varying atom count and complementary label availability."""
    frame_specs = [(6, True), (6, False), (9, True), (9, False)]
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        metadata = {
            "nframes": len(frame_specs),
            "frame_idx_fmt": "012d",
            "type_map": ["O", "H"],
            "system_info": {"natoms": [2, 4]},
            "frame_nlocs": [natoms for natoms, _ in frame_specs],
        }
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for frame_idx, (natoms, has_energy) in enumerate(frame_specs):
            frame = _make_lmdb_frame(natoms=natoms, seed=frame_idx)
            if has_energy:
                frame.pop("forces")
            else:
                frame.pop("energies")
            txn.put(
                format(frame_idx, "012d").encode(),
                msgpack.packb(frame, use_bin_type=True),
            )
    env.close()
    return path


def _make_single_task_config() -> dict:
    return {
        "model": deepcopy(model_se_e2_a),
        "learning_rate": {
            "type": "exp",
            "start_lr": 0.001,
            "stop_lr": 1e-8,
            "decay_steps": 10,
        },
        "optimizer": {
            "type": "Adam",
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 1.0,
            "limit_pref_e": 1.0,
            "start_pref_f": 1.0,
            "limit_pref_f": 1.0,
            "start_pref_v": 1.0,
            "limit_pref_v": 1.0,
        },
        "training": {
            "training_data": {"systems": ["train_system"]},
            "validation_data": {"systems": ["valid_system"]},
            "numb_steps": 10,
        },
        "validating": {
            "full_validation": True,
            "validation_freq": 2,
            "save_best": True,
            "max_best_ckpt": 1,
            "validation_metric": "E:MAE",
            "full_val_file": "val.log",
            "full_val_start": 0.0,
        },
    }


def _make_spin_task_config() -> dict:
    config = _make_single_task_config()
    config["loss"] = {
        "type": "ener_spin",
        "start_pref_e": 1.0,
        "limit_pref_e": 1.0,
        "start_pref_fr": 1.0,
        "limit_pref_fr": 1.0,
        "start_pref_fm": 1.0,
        "limit_pref_fm": 1.0,
    }
    config["validating"]["validation_metric"] = "FR:MAE"
    return config


class TestValidationHelpers(unittest.TestCase):
    @staticmethod
    def _run_best_candidate(
        validator: FullValidator,
        *,
        display_step: int,
        selected_metric_value: float,
        directory_checkpoint: bool = False,
    ) -> str:
        """Exercise selection, writing and reconciliation through the public flow."""

        def save_checkpoint(path: Path, **kwargs) -> None:
            if directory_checkpoint:
                path.mkdir()
            else:
                path.touch()

        with patch.object(
            validator,
            "evaluate_all_systems",
            return_value={validator.metric_key: selected_metric_value},
        ):
            result = validator.run(
                step_id=display_step,
                display_step=display_step,
                lr=1e-3,
                save_checkpoint=save_checkpoint,
            )
        return result.saved_best_path

    def test_resolve_full_validation_start_step(self) -> None:
        self.assertEqual(resolve_full_validation_start_step(0, 2000000), 0)
        self.assertEqual(resolve_full_validation_start_step(0.1, 2000000), 200000)
        self.assertEqual(resolve_full_validation_start_step(5000, 2000000), 5000)
        self.assertIsNone(resolve_full_validation_start_step(1, 2000000))

    def test_full_validator_releases_workspace_after_restoring_model(self) -> None:
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmpdir:
                model = _DummyModel()
                eval_context = MagicMock()
                validator = FullValidator(
                    validating_params={
                        "full_validation": True,
                        "validation_freq": 1,
                        "full_val_start": 0.0,
                        "save_best": False,
                        "full_val_file": str(Path(tmpdir) / "val.log"),
                    },
                    validation_data=_DummyValidationData(),
                    model=model,
                    state_store={},
                    num_steps=10,
                    rank=0,
                    restart_training=False,
                    checkpoint_dir=Path(tmpdir),
                    model_eval_context=lambda: eval_context,
                )

                def evaluate() -> dict[str, float]:
                    self.assertFalse(model.training)
                    if fail:
                        raise RuntimeError("validation failure")
                    return {validator.metric_key: 1.0}

                def release() -> None:
                    self.assertTrue(model.training)
                    eval_context.__exit__.assert_called_once()

                with (
                    patch.object(
                        validator, "evaluate_all_systems", side_effect=evaluate
                    ),
                    patch("torch.cuda.is_available", return_value=True),
                    patch("torch.cuda.empty_cache", side_effect=release) as empty_cache,
                ):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "validation failure"):
                            validator.run(
                                step_id=1, display_step=1, lr=1e-3, save_checkpoint=None
                            )
                    else:
                        result = validator.run(
                            step_id=1, display_step=1, lr=1e-3, save_checkpoint=None
                        )
                        self.assertEqual(result.metrics[validator.metric_key], 1.0)
                empty_cache.assert_called_once()

    def test_full_validator_rotates_best_checkpoint(self) -> None:
        train_infos = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                validator = FullValidator(
                    validating_params={
                        "full_validation": True,
                        "validation_freq": 1,
                        "save_best": True,
                        "max_best_ckpt": 2,
                        "validation_metric": "E:MAE",
                        "full_val_file": "val.log",
                        "full_val_start": 0.0,
                    },
                    validation_data=_DummyValidationData(),
                    model=_DummyModel(),
                    state_store=train_infos,
                    num_steps=10,
                    rank=0,
                    restart_training=False,
                )
                self._run_best_candidate(
                    validator,
                    display_step=1,
                    selected_metric_value=2.0,
                )

                self._run_best_candidate(
                    validator,
                    display_step=2,
                    selected_metric_value=1.0,
                )

                new_best_path = self._run_best_candidate(
                    validator,
                    display_step=3,
                    selected_metric_value=1.5,
                )
            finally:
                os.chdir(old_cwd)

            self.assertEqual(new_best_path, "best.ckpt-3.t-2.pt")
            self.assertEqual(
                sorted(path.name for path in Path(tmpdir).glob("best.ckpt-*.pt")),
                ["best.ckpt-2.t-1.pt", "best.ckpt-3.t-2.pt"],
            )
            self.assertEqual(
                train_infos[TOPK_RECORDS_INFO_KEY],
                [
                    {"metric": 1.0, "step": 2},
                    {"metric": 1.5, "step": 3},
                ],
            )
            self.assertEqual(train_infos[BEST_METRIC_NAME_INFO_KEY], "e:mae")

    def test_resumed_force_ranking_marks_real_atom_normalization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log = Path(tmpdir) / "val.log"
            legacy = "# step E F\n1 500 0\n"
            log.write_text(legacy)
            validator = FullValidator(
                validating_params={
                    "full_validation": True,
                    "validation_freq": 1,
                    "save_best": False,
                    "validation_metric": "F:MAE",
                    "full_val_file": str(log),
                    "full_val_start": 0.0,
                },
                validation_data=_DummyValidationData(),
                model=_DummyModel(),
                state_store={},
                num_steps=10,
                rank=0,
                restart_training=True,
                checkpoint_dir=Path(tmpdir),
            )
            prediction = {"energy": np.array([[2.0]]), "force": np.zeros((1, 12))}
            labels = {
                "find_energy": 1.0,
                "energy": np.zeros((1, 1)),
                "find_force": 1.0,
                "force": np.zeros((1, 12)),
            }
            metrics = compute_full_validation_energy_metrics(
                prediction, labels, natoms=np.array([2]), has_pbc=False
            )
            values = {key: value[0] for key, value in metrics.items()}
            self.assertEqual(values["mae_e_per_atom"], 1.0)
            for step in (2, 3):
                validator._write_log_file(
                    FullValidationResult(step, values, validator.metric_key, 0.0, None)
                )
            text = log.read_text()
            self.assertTrue(text.startswith(legacy))
            self.assertEqual(text.count("real atom counts"), 1)
            self.assertEqual(text.splitlines()[-1].split()[0], "3")

    def test_full_validator_restores_top_k_checkpoints(self) -> None:
        train_infos = {
            BEST_METRIC_NAME_INFO_KEY: "e:mae",
            f"{TOPK_RECORDS_INFO_KEY}_normalization": "current",
            TOPK_RECORDS_INFO_KEY: [
                {"metric": 1.0, "step": 20},
                {"metric": 2.0, "step": 10},
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("best.ckpt-20.t-9.pt").touch()
                Path("best.ckpt-10.t-8.pt").touch()
                Path("best.ckpt-999.t-1.pt").touch()
                FullValidator(
                    validating_params={
                        "full_validation": True,
                        "validation_freq": 1,
                        "save_best": True,
                        "max_best_ckpt": 2,
                        "validation_metric": "E:MAE",
                        "full_val_file": "val.log",
                        "full_val_start": 0.0,
                    },
                    validation_data=_DummyValidationData(),
                    model=_DummyModel(),
                    state_store=train_infos,
                    num_steps=10,
                    rank=0,
                    restart_training=True,
                )
            finally:
                os.chdir(old_cwd)

            self.assertEqual(
                sorted(path.name for path in Path(tmpdir).glob("best.ckpt-*.pt")),
                ["best.ckpt-10.t-2.pt", "best.ckpt-20.t-1.pt"],
            )

    def test_full_validator_writes_best_into_custom_checkpoint_dir(self) -> None:
        train_infos = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                best_dir = Path("nested/best")
                validator = FullValidator(
                    validating_params={
                        "full_validation": True,
                        "validation_freq": 1,
                        "save_best": True,
                        "max_best_ckpt": 1,
                        "validation_metric": "E:MAE",
                        "full_val_file": "val.log",
                        "full_val_start": 0.0,
                    },
                    validation_data=_DummyValidationData(),
                    model=_DummyModel(),
                    state_store=train_infos,
                    num_steps=10,
                    rank=0,
                    restart_training=False,
                    checkpoint_dir=best_dir,
                )
                # The directory is created recursively at construction time.
                self.assertTrue(best_dir.is_dir())
                new_best_path = self._run_best_candidate(
                    validator,
                    display_step=1,
                    selected_metric_value=2.0,
                )
            finally:
                os.chdir(old_cwd)

            self.assertEqual(new_best_path, str(best_dir / "best.ckpt-1.t-1.pt"))

    def test_full_validator_reconciles_directory_checkpoints(self) -> None:
        train_infos = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                validator = FullValidator(
                    validating_params={
                        "full_validation": True,
                        "validation_freq": 1,
                        "save_best": True,
                        "max_best_ckpt": 2,
                        "validation_metric": "E:MAE",
                        "full_val_file": "val.log",
                        "full_val_start": 0.0,
                    },
                    validation_data=_DummyValidationData(),
                    model=_DummyModel(),
                    state_store=train_infos,
                    num_steps=10,
                    rank=0,
                    restart_training=False,
                    best_checkpoint_suffix=".jax",
                )
                self._run_best_candidate(
                    validator,
                    directory_checkpoint=True,
                    display_step=1,
                    selected_metric_value=2.0,
                )

                self._run_best_candidate(
                    validator,
                    directory_checkpoint=True,
                    display_step=2,
                    selected_metric_value=1.0,
                )

                new_best_path = self._run_best_candidate(
                    validator,
                    directory_checkpoint=True,
                    display_step=3,
                    selected_metric_value=1.5,
                )
            finally:
                os.chdir(old_cwd)

            self.assertEqual(new_best_path, "best.ckpt-3.t-2.jax")
            self.assertEqual(
                sorted(path.name for path in Path(tmpdir).glob("best.ckpt-*.jax")),
                ["best.ckpt-2.t-1.jax", "best.ckpt-3.t-2.jax"],
            )

    def test_full_validator_lmdb_full_validation_iterates_nloc_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lmdb_path = _create_mixed_nloc_lmdb(f"{tmpdir}/mixed.lmdb")
            validation_data = LmdbDataset(
                lmdb_path,
                type_map=["O", "H"],
                batch_size=2,
            )
            validator = FullValidator(
                validating_params={
                    "full_validation": True,
                    "validation_freq": 1,
                    "save_best": False,
                    "max_best_ckpt": 1,
                    "validation_metric": "E:MAE",
                    "full_val_file": "val.log",
                    "full_val_start": 0.0,
                },
                validation_data=validation_data,
                model=_DummyModel(),
                state_store={},
                num_steps=10,
                rank=0,
                restart_training=False,
            )
            observed_natoms = []

            def fake_evaluate_system(data_system):
                test_data = data_system.get_test()
                natoms = int(test_data["type"].shape[1])
                nframes = int(test_data["coord"].shape[0])
                observed_natoms.append(natoms)
                return {
                    "mae_e_per_atom": (float(natoms), nframes),
                    "rmse_e_per_atom": (float(natoms), nframes),
                }

            with patch.object(
                validator,
                "_evaluate_system",
                side_effect=fake_evaluate_system,
            ) as evaluate_system:
                metrics = validator.evaluate_all_systems()

        self.assertEqual(observed_natoms, [6, 9, 12])
        self.assertEqual(evaluate_system.call_count, 3)
        self.assertAlmostEqual(metrics["mae_e_per_atom"], 8.4)
        self.assertAlmostEqual(metrics["rmse_e_per_atom"], np.sqrt(75.6))

    def test_full_validator_lmdb_excludes_default_filled_partial_labels(self) -> None:
        """Each optional-label metric must see only frames that provide it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lmdb_path = _create_partially_labeled_lmdb(f"{tmpdir}/partial.lmdb")
            validation_data = LmdbDataset(
                lmdb_path,
                type_map=["O", "H"],
                batch_size=2,
            )
            validation_data.add_data_requirement(
                [
                    DataRequirementItem(
                        "energy", 1, atomic=False, must=False, default=7.0
                    ),
                    DataRequirementItem(
                        "force", 3, atomic=True, must=False, default=11.0
                    ),
                ]
            )
            validator = FullValidator(
                validating_params={
                    "full_validation": True,
                    "validation_freq": 1,
                    "save_best": False,
                    "max_best_ckpt": 1,
                    "validation_metric": "E:MAE",
                    "full_val_file": "val.log",
                    "full_val_start": 0.0,
                },
                validation_data=validation_data,
                model=_DummyModel(),
                state_store={},
                num_steps=10,
                rank=0,
                restart_training=False,
            )
            observed_flags = []

            def evaluate_label_group(data_system):
                test_data = data_system.get_test()
                natoms = int(test_data["type"].shape[1])
                nframes = int(test_data["coord"].shape[0])
                observed_flags.append(
                    (
                        float(test_data["find_energy"]),
                        float(test_data["find_force"]),
                        nframes,
                    )
                )
                prediction = {
                    "energy": np.zeros((nframes, 1)),
                    "force": np.zeros((nframes, natoms, 3)),
                }
                return validator.profile.compute_system_metrics(
                    prediction, test_data, natoms, True
                )

            with patch.object(
                validator,
                "_evaluate_system",
                side_effect=evaluate_label_group,
            ):
                metrics = validator.evaluate_all_systems()

        self.assertCountEqual(observed_flags, [(1.0, 0.0, 2), (0.0, 1.0, 2)])
        self.assertAlmostEqual(metrics["mae_e_per_atom"], 2.0 / 6.0)
        self.assertAlmostEqual(metrics["rmse_e_per_atom"], 2.0 / 6.0)
        self.assertAlmostEqual(metrics["mae_f"], 1.0)
        self.assertAlmostEqual(metrics["rmse_f"], 1.0)

    def test_full_validator_lmdb_groups_nloc_and_label_availability(self) -> None:
        """Full validation must preserve both dimensions of its tuple key."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lmdb_path = _create_mixed_nloc_partially_labeled_lmdb(
                f"{tmpdir}/mixed-partial.lmdb"
            )
            validation_data = LmdbDataset(
                lmdb_path,
                type_map=["O", "H"],
                batch_size=2,
            )
            validation_data.add_data_requirement(
                [
                    DataRequirementItem(
                        "energy", 1, atomic=False, must=False, default=7.0
                    ),
                    DataRequirementItem(
                        "force", 3, atomic=True, must=False, default=11.0
                    ),
                ]
            )
            validator = FullValidator(
                validating_params={
                    "full_validation": True,
                    "validation_freq": 1,
                    "save_best": False,
                    "max_best_ckpt": 1,
                    "validation_metric": "E:MAE",
                    "full_val_file": "val.log",
                    "full_val_start": 0.0,
                },
                validation_data=validation_data,
                model=_DummyModel(),
                state_store={},
                num_steps=10,
                rank=0,
                restart_training=False,
            )
            observed_groups = []

            def record_group(data_system):
                test_data = data_system.get_test()
                observed_groups.append(
                    (
                        int(test_data["type"].shape[1]),
                        float(test_data["find_energy"]),
                        float(test_data["find_force"]),
                    )
                )
                return {}

            with patch.object(validator, "_evaluate_system", side_effect=record_group):
                validator.evaluate_all_systems()

        self.assertCountEqual(
            observed_groups,
            [(6, 1.0, 0.0), (6, 0.0, 1.0), (9, 1.0, 0.0), (9, 0.0, 1.0)],
        )

    def test_full_validator_lmdb_snapshot_requires_type_map(self) -> None:
        validator = FullValidator(
            validating_params={
                "full_validation": True,
                "validation_freq": 1,
                "save_best": False,
                "max_best_ckpt": 1,
                "validation_metric": "E:MAE",
                "full_val_file": "val.log",
                "full_val_start": 0.0,
            },
            validation_data=_DummyValidationData(),
            model=_DummyModel(),
            state_store={},
            num_steps=10,
            rank=0,
            restart_training=False,
        )

        with self.assertRaisesRegex(TypeError, "LMDB type_map"):
            validator._get_lmdb_test_data_snapshot(_LmdbDatasetWithoutTypeMap())


class TestValidationArgcheck(unittest.TestCase):
    def test_normalize_accepts_amp_infer(self) -> None:
        config = _make_single_task_config()
        normalized = normalize(config)
        self.assertFalse(normalized["validating"]["amp_infer"])

        config["validating"]["amp_infer"] = True
        normalized = normalize(config)
        self.assertTrue(normalized["validating"]["amp_infer"])

    def test_normalize_rejects_missing_validation_data(self) -> None:
        config = _make_single_task_config()
        del config["training"]["validation_data"]
        with self.assertRaisesRegex(ValueError, "training.validation_data"):
            normalize(config)

    def test_normalize_rejects_inactive_prefactor_metric(self) -> None:
        for start_pref_f, limit_pref_f in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
            with self.subTest(
                start_pref_f=start_pref_f,
                limit_pref_f=limit_pref_f,
            ):
                config = _make_single_task_config()
                config["validating"]["validation_metric"] = "F:RMSE"
                config["loss"]["start_pref_f"] = start_pref_f
                config["loss"]["limit_pref_f"] = limit_pref_f
                with self.assertRaisesRegex(ValueError, "start_pref_f"):
                    normalize(config)

    def test_normalize_rejects_invalid_metric(self) -> None:
        config = _make_single_task_config()
        config["validating"]["validation_metric"] = "X:MAE"
        with self.assertRaisesRegex(ArgumentValueError, "validation_metric"):
            normalize(config)

    def test_normalize_rejects_invalid_metric_with_num_epoch_schedule(self) -> None:
        config = _make_single_task_config()
        del config["training"]["numb_steps"]
        config["training"]["numb_epoch"] = 1.0
        config["validating"]["validation_metric"] = "F:RMSE"
        config["validating"]["full_val_start"] = 2
        config["loss"]["limit_pref_f"] = 0.0
        with self.assertRaisesRegex(ValueError, "start_pref_f"):
            normalize(config)

    def test_normalize_rejects_nonpositive_max_best_ckpt(self) -> None:
        config = _make_single_task_config()
        config["validating"]["max_best_ckpt"] = 0
        with self.assertRaisesRegex(ArgumentValueError, "max_best_ckpt"):
            normalize(config)

    def test_normalize_accepts_spin_force_metric(self) -> None:
        config = _make_spin_task_config()
        normalized = normalize(config)
        self.assertEqual(normalized["validating"]["validation_metric"], "FR:MAE")

    def test_normalize_rejects_energy_force_metric_for_spin(self) -> None:
        config = _make_spin_task_config()
        config["validating"]["validation_metric"] = "F:MAE"
        with self.assertRaisesRegex(ValueError, "spin training"):
            normalize(config)

    def test_normalize_rejects_spin_force_metric_for_energy(self) -> None:
        config = _make_single_task_config()
        config["validating"]["validation_metric"] = "FR:MAE"
        with self.assertRaisesRegex(ValueError, "energy training"):
            normalize(config)

    def test_normalize_rejects_inactive_spin_prefactor_metric(self) -> None:
        config = _make_spin_task_config()
        config["validating"]["validation_metric"] = "FM:RMSE"
        config["loss"]["limit_pref_fm"] = 0.0
        with self.assertRaisesRegex(ValueError, "start_pref_fm"):
            normalize(config)


class TestFullValidationMetricProfiles(unittest.TestCase):
    def test_spin_profile_splits_real_and_magnetic_forces(self) -> None:
        prediction = {
            "energy": np.array([[6.0]]),
            "force": np.array([[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]]),
            "force_mag": np.array(
                [[10.0, 10.0, 10.0, 99.0, 99.0, 99.0, 20.0, 20.0, 20.0]]
            ),
            "mask_mag": np.array([[True, False, True]]),
        }
        test_data = {
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_force_mag": 1.0,
            "energy": np.array([[0.0]]),
            "force": np.zeros((1, 9)),
            "force_mag": np.zeros((1, 9)),
        }
        metrics = compute_full_validation_spin_metrics(
            prediction, test_data, natoms=3, has_pbc=False
        )
        # Energy is normalized per atom: |6| / 3 = 2.
        self.assertAlmostEqual(metrics["mae_e_per_atom"][0], 2.0)
        self.assertAlmostEqual(metrics["rmse_e_per_atom"][0], 2.0)
        # Real force spans all three atoms (nine components).
        self.assertAlmostEqual(metrics["mae_fr"][0], 2.0)
        self.assertAlmostEqual(metrics["rmse_fr"][0], np.sqrt(42.0 / 9.0))
        self.assertEqual(metrics["mae_fr"][1], 9.0)
        # Magnetic force only sees masked atoms 0 and 2 (six components).
        self.assertAlmostEqual(metrics["mae_fm"][0], 15.0)
        self.assertAlmostEqual(metrics["rmse_fm"][0], np.sqrt(250.0))
        self.assertEqual(metrics["mae_fm"][1], 6.0)

    def test_profile_tables_derive_consistently_from_families(self) -> None:
        for profile in FULL_VALIDATION_PROFILES.values():
            with self.subTest(profile=profile.name):
                self.assertEqual(
                    set(profile.metric_key_map), set(profile.prefactor_by_metric)
                )
                self.assertEqual(
                    set(profile.metric_family_by_key.values()),
                    set(profile.unit_by_family),
                )
                for metric, key in profile.metric_key_map.items():
                    self.assertEqual(
                        profile.metric_family_by_key[key], metric.split(":")[0]
                    )

    def test_second_rank_column_follows_the_selected_metric(self) -> None:
        for profile in FULL_VALIDATION_PROFILES.values():
            with self.subTest(profile=profile.name):
                default = [label for label, _ in profile.columns("e:mae")]
                self.assertIn("S_MAE", default)
                self.assertNotIn("V_MAE", default)
                selected = [label for label, _ in profile.columns("v:rmse")]
                self.assertIn("V_RMSE", selected)
                self.assertNotIn("S_RMSE", selected)
                # Every selectable metric stays reachable by the
                # best-checkpoint selector, and one trained quantity never
                # occupies two columns.
                quantities = {family.prefactors for family in profile.families}
                for metric, key in profile.metric_key_map.items():
                    columns = profile.columns(metric)
                    self.assertIn(key, [column_key for _, column_key in columns])
                    self.assertEqual(len(columns), 2 * len(quantities))

    def test_virial_metric_selectors_remain_accepted(self) -> None:
        for metric in ("V:MAE", "V:RMSE", "v:mae", "v:rmse"):
            self.assertTrue(is_valid_full_validation_metric(metric))

    def test_energy_profile_reports_stress_and_per_atom_virial(self) -> None:
        # A 2 Angstrom cubic cell has volume 8, so a unit virial error becomes
        # 1/8 in stress and 1/natoms in per-atom virial.
        prediction = {
            "energy": np.zeros((1, 1)),
            "force": np.zeros((1, 12)),
            "virial": np.ones((1, 9)),
        }
        test_data = {
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_virial": 1.0,
            "energy": np.zeros((1, 1)),
            "force": np.zeros((1, 12)),
            "virial": np.zeros((1, 9)),
            "box": np.tile((np.eye(3) * 2.0).reshape(9), (1, 1)),
        }
        metrics = compute_full_validation_energy_metrics(
            prediction, test_data, natoms=4, has_pbc=True
        )
        self.assertAlmostEqual(metrics["mae_v_per_atom"][0], 0.25)
        self.assertAlmostEqual(metrics["rmse_v_per_atom"][0], 0.25)
        self.assertAlmostEqual(metrics["mae_s"][0], 0.125)
        self.assertAlmostEqual(metrics["rmse_s"][0], 0.125)
        # The two presentations carry the same virial error under different
        # normalizations.
        self.assertAlmostEqual(
            metrics["mae_s"][0] * 8.0, metrics["mae_v_per_atom"][0] * 4.0
        )

    def test_singular_cell_drops_stress_but_keeps_virial(self) -> None:
        prediction = {
            "energy": np.zeros((1, 1)),
            "force": np.zeros((1, 12)),
            "virial": np.ones((1, 9)),
        }
        test_data = {
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_virial": 1.0,
            "energy": np.zeros((1, 1)),
            "force": np.zeros((1, 12)),
            "virial": np.zeros((1, 9)),
            "box": np.zeros((1, 9)),
        }
        metrics = compute_full_validation_energy_metrics(
            prediction, test_data, natoms=4, has_pbc=True
        )
        self.assertIn("mae_v_per_atom", metrics)
        self.assertNotIn("mae_s", metrics)

    def test_spin_profile_omits_magnetic_force_when_unavailable(self) -> None:
        prediction = {
            "energy": np.array([[3.0]]),
            "force": np.zeros((1, 9)),
            "force_mag": np.zeros((1, 9)),
            "mask_mag": np.array([[True, False, True]]),
        }
        test_data = {
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_force_mag": 0.0,
            "energy": np.array([[0.0]]),
            "force": np.zeros((1, 9)),
        }
        metrics = compute_full_validation_spin_metrics(
            prediction, test_data, natoms=3, has_pbc=False
        )
        self.assertIn("mae_fr", metrics)
        self.assertNotIn("mae_fm", metrics)

    def test_full_validator_conditions_on_the_frame_charge_spin(self) -> None:
        """Mixed labels retain frame conditions and their own sample weights."""
        model = get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa3",
                    "repflow": {
                        "n_dim": 8,
                        "e_dim": 6,
                        "a_dim": 4,
                        "nlayers": 1,
                        "e_rcut": 4.0,
                        "e_rcut_smth": 0.5,
                        "e_sel": 12,
                        "a_rcut": 3.5,
                        "a_rcut_smth": 0.5,
                        "a_sel": 8,
                        "axis_neuron": 4,
                        "update_angle": False,
                    },
                    "add_chg_spin_ebd": True,
                    "default_chg_spin": [0.0, 1.0],
                    "seed": 1,
                },
                "fitting_net": {
                    "neuron": [8, 8],
                    "seed": 1,
                    "numb_fparam": 1,
                    "default_fparam": [0.25],
                },
            }
        ).to(DEVICE)
        nframes, natoms = 4, 5
        rng = np.random.default_rng(3)
        coord = 3.0 * rng.random((nframes, natoms * 3))
        atom_types = np.tile(np.array([0, 0, 1, 1, 1]), (nframes, 1))
        charge_spin = np.array([[1.0, 2.0], [0.0, 1.0], [-1.0, 2.0], [1.0, 2.0]])
        fparam = np.array([[0.5], [0.25], [-1.0], [2.0]])
        label = model(
            torch.tensor(coord.reshape(nframes, natoms, 3), device=DEVICE),
            torch.tensor(atom_types, device=DEVICE),
            charge_spin=torch.tensor(charge_spin, device=DEVICE),
            fparam=torch.tensor(fparam, device=DEVICE),
        )
        energy = label["energy"].detach().cpu().numpy().reshape(nframes, 1)
        force = label["force"].detach().cpu().numpy().reshape(nframes, -1)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            np.savetxt(path / "type.raw", atom_types[0], fmt="%d")
            (path / "nopbc").touch()
            for i, rows in enumerate((slice(0, 1), slice(1, 2), slice(2, 4))):
                folder = path / f"set.{i:03d}"
                folder.mkdir()
                np.save(folder / "coord.npy", coord[rows])
                np.save(folder / "energy.npy", energy[rows])
                if i != 1:
                    np.save(folder / "charge_spin.npy", charge_spin[rows])
                    np.save(folder / "fparam.npy", fparam[rows])
                    np.save(folder / "force.npy", force[rows] + i)

            data = DeepmdData(tmpdir, shuffle_test=False)
            data.add("energy", 1, high_prec=True)
            data.add("force", 3, atomic=True)
            data.add("charge_spin", 2)
            data.add("fparam", 1)
            validator = FullValidator(
                validating_params={"validation_metric": "F:MAE"},
                validation_data=data,
                model=model,
                state_store={},
                num_steps=10,
                rank=0,
                checkpoint_dir=path,
                restart_training=False,
            )
            for budget in ("5", "1000"):
                with patch.dict(os.environ, DP_TEST_CHUNK_ATOMS=budget):
                    metrics = validator._evaluate_system(data)
                    result = validator._evaluate(display_step=1)
                self.assertAlmostEqual(metrics["mae_e_per_atom"][0], 0.0, places=10)
                np.testing.assert_allclose(metrics["mae_f"], [4.0 / 3.0, 45])
                np.testing.assert_allclose(metrics["rmse_f"], [np.sqrt(8.0 / 3.0), 45])
                self.assertAlmostEqual(result.selected_metric_value, 4.0 / 3.0)

    def test_predict_outputs_emits_real_and_magnetic_forces(self) -> None:
        model = get_model(deepcopy(model_spin)).to(DEVICE)
        nframes = 2
        natoms = 5
        rng = np.random.default_rng(0)
        coord = 3.0 * rng.random((nframes, natoms * 3))
        atom_types = np.tile(np.array([0, 0, 0, 1, 1]), (nframes, 1))
        box = np.tile((np.eye(3) * 6.0).reshape(9), (nframes, 1))
        spin = 0.5 * rng.random((nframes, natoms * 3))
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                validator = FullValidator(
                    validating_params={
                        "full_validation": True,
                        "validation_freq": 1,
                        "save_best": False,
                        "max_best_ckpt": 1,
                        "validation_metric": "FR:MAE",
                        "full_val_file": "val.log",
                        "full_val_start": 0.0,
                    },
                    validation_data=_DummyValidationData(),
                    model=model,
                    state_store={},
                    num_steps=10,
                    rank=0,
                    restart_training=False,
                )
                self.assertIs(validator.profile, SPIN_FULL_VALIDATION_PROFILE)
                prediction = validator._predict_outputs(
                    coord=coord,
                    atom_types=atom_types,
                    box=box,
                    fparam=None,
                    aparam=None,
                    charge_spin=None,
                    spin=spin,
                    include_virial=False,
                    natoms=natoms,
                    nframes=nframes,
                )
            finally:
                os.chdir(old_cwd)

        self.assertEqual(prediction["energy"].shape, (nframes, 1))
        self.assertEqual(prediction["force"].shape, (nframes, natoms * 3))
        self.assertEqual(prediction["force_mag"].shape, (nframes, natoms * 3))
        self.assertEqual(prediction["mask_mag"].shape, (nframes, natoms))
        self.assertNotIn("virial", prediction)
        # use_spin=[True, False, False] makes only type-0 atoms magnetic.
        expected_mask = np.tile(
            np.array([True, True, True, False, False]), (nframes, 1)
        )
        np.testing.assert_array_equal(
            prediction["mask_mag"].astype(bool), expected_mask
        )
