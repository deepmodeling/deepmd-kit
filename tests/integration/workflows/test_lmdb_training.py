# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB data through loss evaluation, task scheduling and training."""

import copy
import os
import tempfile
import unittest

import numpy as np
import torch

from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.prepare.samples import (
    make_stat_input,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.lmdb import (
    training_array,
    training_frame,
    write_lmdb,
    write_training_lmdb,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.integration.workflows.lmdb_training import (
    _TrainingDirectory,
)


def _create_partially_labeled_lmdb(path: str, *, indexed: bool = False) -> None:
    """Write frames split between energy-only and force-only labels."""
    nframes = 4
    natoms = 6
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": "012d",
        "system_info": {"natoms": [3, 3]},
        "frame_nlocs": [natoms] * nframes,
    }
    if indexed:
        metadata["label_availability"] = {
            "version": 1,
            "signatures": [["energy"], ["force"]],
            "frame_ids": bytes(index % 2 for index in range(nframes)),
        }
    frames = [training_frame(natoms, index) for index in range(nframes)]
    for index, frame in enumerate(frames):
        del frame["forces" if index % 2 == 0 else "energies"]
    write_lmdb(path, metadata, frames)


class TestLmdbLossInputs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())

    def test_default_atom_pref_does_not_partition_training_data(self) -> None:
        """Unit defaults keep mixed atom_pref frames compatible."""
        path = os.path.join(self.tmpdir, "default_atom_pref.lmdb")
        frames = [training_frame(6, i) for i in range(8)]
        for frame in frames[::2]:
            frame["atom_pref"] = training_array(np.full(6, 2.0))
        metadata = {
            "nframes": 8,
            "frame_idx_fmt": "012d",
            "system_info": {"formula": "O3H3", "natoms": [3, 3], "nframes": 8},
        }
        write_lmdb(path, metadata, frames)

        loss = EnergyLoss(
            starter_learning_rate=0.002,
            start_pref_e=20.0,
            limit_pref_e=20.0,
            start_pref_f=0.0,
            limit_pref_f=0.0,
            start_pref_pf=20.0,
            limit_pref_pf=20.0,
            start_pref_v=5.0,
            limit_pref_v=5.0,
            loss_func="mae",
            f_use_norm=True,
            use_default_pf=True,
        )
        ds = LmdbDataSystem(
            lmdb_path=path,
            type_map=["O", "H"],
            batch_size="mix:30000",
            seed=0,
        )
        ds.add_data_requirements(loss.label_requirement)
        try:
            self.assertEqual(ds.get_stat_nsystems(), 1)
            batch = ds.get_batch()
            ids = np.asarray(batch["fid"])
            np.testing.assert_array_equal(np.sort(ids), np.arange(8))
            weights = np.where(ids % 2 == 0, 2.0, 1.0)
            np.testing.assert_array_equal(
                batch["atom_pref"], np.repeat(weights[:, None], 18, axis=1)
            )
            self.assertEqual(float(batch["find_atom_pref"]), 1.0)
            model_output = {
                "energy": np.zeros_like(batch["energy"]),
                "force": np.zeros_like(batch["force"]),
                "virial": np.zeros_like(batch["virial"]),
                "atom_energy": np.zeros((len(ids), 6, 1), dtype=batch["energy"].dtype),
            }
            loss_value, metrics = loss(0.002, 6, model_output, batch)
            self.assertTrue(np.isfinite(loss_value))
            self.assertIn("mae_pf", metrics)
        finally:
            ds.close()

    def test_missing_force_disables_default_prefactor_force_loss(self) -> None:
        """Default atom weights cannot supervise a frame without force."""
        path = os.path.join(self.tmpdir, "partial_force_for_pf.lmdb")
        _create_partially_labeled_lmdb(path, indexed=True)
        loss = EnergyLoss(
            starter_learning_rate=1.0,
            start_pref_e=0.0,
            limit_pref_e=0.0,
            start_pref_f=0.0,
            limit_pref_f=0.0,
            start_pref_pf=1.0,
            limit_pref_pf=1.0,
            use_default_pf=True,
        )
        ds = LmdbDataSystem(
            lmdb_path=path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
            num_workers=0,
        )
        ds.add_data_requirements(loss.label_requirement)
        try:
            observed: dict[float, float] = {}
            for _ in range(2):
                batch = ds.get_batch()
                nframes, nloc = batch["atype"].shape
                model_output = {
                    "energy": np.zeros_like(batch.get("energy", np.zeros(nframes))),
                    "force": np.zeros_like(batch["force"]),
                    "virial": np.zeros((nframes, 9), dtype=batch["force"].dtype),
                    "atom_energy": np.zeros(
                        (nframes, nloc, 1),
                        dtype=batch["force"].dtype,
                    ),
                }
                loss_value, metrics = loss(
                    1.0,
                    nloc,
                    model_output,
                    batch,
                )
                find_force = float(batch["find_force"])
                observed[find_force] = float(loss_value)
                if find_force == 0.0:
                    self.assertTrue(np.isnan(metrics["rmse_pf"]))

            self.assertEqual(observed[0.0], 0.0)
            self.assertGreater(observed[1.0], 0.0)
        finally:
            ds.close()

    def test_partial_labels_follow_training_and_statistics_frames(self) -> None:
        partial_path = os.path.join(self.tmpdir, "partial.lmdb")
        _create_partially_labeled_lmdb(partial_path)
        ds = LmdbDataSystem(
            lmdb_path=partial_path,
            type_map=["O", "H"],
            batch_size=4,
            seed=0,
        )
        ds.add_data_requirements(
            [
                DataRequirementItem(
                    "energy", ndof=1, atomic=False, must=False, default=7.0
                ),
                DataRequirementItem(
                    "force", ndof=3, atomic=True, must=False, default=11.0
                ),
            ]
        )

        try:
            batch = ds.get_batch()
            force = np.asarray(batch["fid"]) % 2
            np.testing.assert_array_equal(batch["find_force"], force)
            np.testing.assert_array_equal(batch["find_energy"], 1 - force)
            np.testing.assert_array_equal(batch["force"][force == 0], 11.0)
            np.testing.assert_array_equal(batch["energy"][force == 1], 7.0)

            stat_samples = make_stat_input(ds, nbatches=10)
            stat_availability = {
                (float(sample["find_energy"]), float(sample["find_force"]))
                for sample in stat_samples
            }
            self.assertEqual(stat_availability, {(1.0, 0.0), (0.0, 1.0)})
            self.assertTrue(
                all(sample["coord"].shape[0] == 2 for sample in stat_samples)
            )
        finally:
            ds.close()


class TestLmdbTrainingLoop(_TrainingDirectory):
    def test_task_policy_uses_grouped_epoch_lengths(self) -> None:
        """The task probabilities follow the workloads of their own readers."""
        from tests.cases.training.multitask import (
            _descriptor_se_e2_a,
            _make_multitask_config,
        )

        first, second = os.path.abspath("first.lmdb"), os.path.abspath("second.lmdb")
        write_training_lmdb(first, nframes=2, natoms=6)
        write_training_lmdb(second, nframes=8, natoms=8)
        script = _make_multitask_config(_descriptor_se_e2_a, numb_steps=10)
        training = script["training"]
        del training["model_prob"]
        training["model_prob_policy"] = "epoch_length"
        training["data_dict"] = {
            "model_1": {
                "training_data": [
                    {"systems": first, "batch_size": 1, "prob": 0.5},
                    {"systems": second, "batch_size": 2, "prob": 0.5},
                ]
            },
            "model_2": {"training_data": {"systems": first, "batch_size": 1}},
        }
        trainer = self._trainer(*resolve_training(script))
        np.testing.assert_allclose(
            [task.probability for task in trainer.tasks.values()], [0.8, 0.2]
        )

    def test_training_consumes_weighted_lmdb_groups(self) -> None:
        config = self._make_lmdb_config(numb_steps=2)
        config["training"]["seed"] = 12
        config["training"]["training_data"] = [
            {
                "systems": self.lmdb_path,
                "batch_size": 1,
                "prob": 0.6,
                "min_pair_dist": 0.1,
            },
            {"systems": self.val_lmdb_path, "batch_size": 2, "prob": 0.4},
        ]
        config["training"]["validation_data"]["systems"] = [
            self.lmdb_path,
            self.val_lmdb_path,
        ]
        trainer = self._trainer(*resolve_training(config))
        sizes = []

        def observe(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
            if module.training:
                sizes.append(len(kwargs["label"]["energy"]))

        with trainer.wrapper.register_forward_pre_hook(observe, with_kwargs=True):
            trainer.run()
        self.assertCountEqual(sizes, [1, 2])

    def test_numb_epoch_counts_passes_over_the_lmdb(self) -> None:
        """One epoch is one pass over the frames of the LMDB."""
        config = self._make_lmdb_config()
        del config["training"]["numb_steps"]
        config["training"]["numb_epoch"] = 2.0
        trainer = self._trainer(*resolve_training(config))

        # train.lmdb holds eight frames, read one frame per batch.
        self.assertEqual(trainer.num_steps, 2 * 8)

    def test_partial_preset_covers_types_outside_the_statistics_sample(self) -> None:
        """A cached sample of O2 alone cannot establish coverage of OH."""
        oxygen = training_frame(2, 0)
        oxygen.update(atom_numbs=[2, 0], atom_types=training_array(np.array([0, 0])))
        path = write_lmdb(
            "pairs.lmdb",
            {"nframes": 2, "frame_idx_fmt": "012d", "type_map": ["O", "H"]},
            [oxygen, training_frame(2, 1)],
        )
        # A single oxygen pair has no neighborhood-mass variance for calibration.
        config = _make_config(numb_steps=2, model=se_a_water_model())
        del config["training"]["validation_data"]
        config["training"]["training_data"]["systems"] = path
        config["training"]["stat_file"] = "stats"
        config["model"]["preset_out_bias"] = {"energy": {"O": -10.0, "H": -3.0}}
        trainer = self._trainer(*resolve_training(copy.deepcopy(config)))
        self.assertEqual(
            trainer.tasks["Default"].model.atomic_model.observed_type, ["O"]
        )
        trainer.run()

        config["training"].update(stat_file_mode="read", save_dir="incomplete")
        del config["model"]["preset_out_bias"]["energy"]["H"]
        trainer = self._trainer(*resolve_training(config))
        with self.assertRaisesRegex(
            ValueError, r"preset_out_bias.*elements \['H'\]"
        ) as err:
            trainer.run()
        self.assertIn(
            f"Rank 0, task 'Default', source 0 ({os.path.abspath(path)}), frame 1",
            str(err.exception),
        )
