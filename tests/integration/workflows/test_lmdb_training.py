# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB data through loss evaluation, task scheduling and training."""

import copy
import os
import tempfile
import unittest
from contextlib import (
    chdir,
)
from functools import (
    cached_property,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import numpy as np
import torch

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.samples import (
    make_stat_input,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train.batches import (
    BatchPrefetch,
)
from deepmd.train.loss import (
    EnergyLoss,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.run import (
    Trainer,
)
from deepmd.train.workflow import (
    TrainingBindings,
    get_trainer,
    resolve_training,
)

from ...cases.data.lmdb import (
    write_lmdb,
)
from ...cases.training.config import (
    _make_config,
)
from ...cases.training.lmdb_training import (
    _create_test_lmdb,
    _encode_array,
    _make_frame,
    write_mixed_lmdb,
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
    frames = [_make_frame(natoms, index) for index in range(nframes)]
    for index, frame in enumerate(frames):
        del frame["forces" if index % 2 == 0 else "energies"]
    write_lmdb(path, metadata, frames)


def _create_mixed_nloc_test_lmdb(
    path: str, *, include_spin: bool = False, frames_per_size: int = 5
) -> None:
    """Write equal numbers of six-atom and nine-atom frames."""
    sizes = [6] * frames_per_size + [9] * frames_per_size
    frames = (
        _make_frame(nloc, i, include_spin=include_spin) for i, nloc in enumerate(sizes)
    )
    write_mixed_lmdb(path, sizes, frames)


class TestLmdbLossInputs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())

    def test_default_atom_pref_does_not_partition_training_data(self) -> None:
        """Unit defaults keep mixed atom_pref frames compatible."""
        path = os.path.join(self.tmpdir, "default_atom_pref.lmdb")
        frames = [_make_frame(6, i) for i in range(8)]
        for frame in frames[::2]:
            frame["atom_pref"] = _encode_array(np.full(6, 2.0))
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


class _TrainingDirectory(unittest.TestCase):
    """Keep model files private to each training and restart sequence."""

    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(directory))

    @cached_property
    def mixed_lmdb_path(self) -> str:
        path = os.path.abspath("mixed.lmdb")
        _create_mixed_nloc_test_lmdb(path)
        return path

    def _trainer(
        self, config: dict, bindings: TrainingBindings = TrainingBindings()
    ) -> Trainer:
        trainer = get_trainer(config, bindings)
        self.addCleanup(trainer.close)
        return trainer

    @staticmethod
    def _training_batch(trainer: Trainer) -> dict:
        """Inspect the first batch actually consumed by the optimizer."""
        data = trainer.tasks["Default"].training_data
        get_batch = data.get_batch
        batches = []

        def observe() -> dict:
            batch = get_batch()
            if not batches:
                batches.append(batch)
            return batch

        with patch.object(data, "get_batch", observe):
            trainer.run()
        return batches[0]


class TestLmdbTrainingLoop(_TrainingDirectory):
    def _make_lmdb_config(self, numb_steps: int = 3) -> dict:
        self.lmdb_path = os.path.abspath("train.lmdb")
        self.val_lmdb_path = os.path.abspath("val.lmdb")
        _create_test_lmdb(self.lmdb_path, nframes=8, natoms=6)
        _create_test_lmdb(self.val_lmdb_path, nframes=4, natoms=6)
        config = _make_config(numb_steps=numb_steps)
        training = config["training"]
        training["training_data"]["systems"] = self.lmdb_path
        training["validation_data"]["systems"] = self.val_lmdb_path
        training["disp_freq"] = numb_steps
        return config

    def test_task_policy_uses_grouped_epoch_lengths(self) -> None:
        """The task probabilities follow the workloads of their own readers."""
        from ...cases.training.multitask import (
            _descriptor_se_e2_a,
            _make_multitask_config,
        )

        first, second = os.path.abspath("first.lmdb"), os.path.abspath("second.lmdb")
        _create_test_lmdb(first, nframes=2, natoms=6)
        _create_test_lmdb(second, nframes=8, natoms=8)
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

    def test_get_trainer_runs_weighted_lmdb_groups(self) -> None:
        config = self._make_lmdb_config(numb_steps=2)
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
        data = trainer.tasks["Default"].training_data
        np.testing.assert_allclose(data.sys_probs, [0.6, 0.4])
        trainer.run()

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
        oxygen = _make_frame(2, 0)
        oxygen.update(atom_numbs=[2, 0], atom_types=_encode_array(np.array([0, 0])))
        path = write_lmdb(
            "pairs.lmdb",
            {"nframes": 2, "frame_idx_fmt": "012d", "type_map": ["O", "H"]},
            [oxygen, _make_frame(2, 1)],
        )
        config = _make_config(numb_steps=2)
        del config["training"]["validation_data"]
        config["training"]["training_data"]["systems"] = path
        config["training"]["stat_file"] = "stats"
        config["model"]["preset_out_bias"] = {"energy": {"O": -10.0, "H": -3.0}}
        trainer = self._trainer(*resolve_training(copy.deepcopy(config)))
        self.assertEqual(
            trainer.tasks["Default"].model.atomic_model.observed_type, ["O"]
        )
        trainer.run()

        config["training"]["stat_file_mode"] = "read"
        del config["model"]["preset_out_bias"]["energy"]["H"]
        trainer = self._trainer(*resolve_training(config))
        with self.assertRaisesRegex(ValueError, r"preset_out_bias.*elements \['H'\]"):
            trainer.run()

    def test_numb_epoch_counts_mixed_nloc_batches(self) -> None:
        """One epoch of a ``mix:N`` dataset is one pass over its padded batches.

        The batch count of a mixed-nloc pass depends on how the shuffle groups
        atom counts, so an epoch can only be measured on the sampler the
        trainer will actually draw from, not on a nominal batch size.
        """
        config = self._make_lmdb_config()
        del config["training"]["numb_steps"]
        config["training"]["numb_epoch"] = 3.0
        config["training"]["training_data"]["systems"] = self.mixed_lmdb_path
        config["training"]["training_data"]["batch_size"] = "mix:27"
        trainer = self._trainer(*resolve_training(config))

        data = trainer.tasks["Default"].training_data
        self.assertEqual(trainer.num_steps, 3 * data.nbatches[0])

    def test_mixed_nloc_statistics_and_training(self) -> None:
        """A shutdown after fixed-nloc training closes the worker pool."""
        config = self._make_lmdb_config(numb_steps=2)
        config["model"]["data_stat_nbatch"] = 10
        config["training"]["training_data"].update(
            systems=self.mixed_lmdb_path, batch_size=2
        )
        with patch.dict(os.environ, {"DP_LMDB_NUM_WORKERS": "2"}):
            trainer = self._trainer(*resolve_training(config))
            data = trainer.tasks["Default"].training_data
            self.assertEqual(data.get_stat_nsystems(), 2)
            trainer.run()
        self.assertTrue(data._batch_iterator.closed)
        self.assertIsNone(data._batch_iterator._pool)
        self.assertTrue(data._reader.closed)

    def test_mix_batch_size_trains_on_padded_batches(self) -> None:
        """``mix:N`` reaches the trainer and its padded batches train."""
        config = self._make_lmdb_config(numb_steps=2)
        config["model"]["data_stat_nbatch"] = 10
        _create_mixed_nloc_test_lmdb("pair.lmdb", frames_per_size=1)
        config["training"]["training_data"].update(
            systems="pair.lmdb", batch_size="mix:27"
        )
        trainer = self._trainer(*resolve_training(config))
        data = trainer.tasks["Default"].training_data
        # Statistics keep their own fixed-nloc view, so padding never
        # reaches the per-type accumulators.
        self.assertEqual(data.get_stat_nsystems(), 2)
        for sys_idx in range(data.get_stat_nsystems()):
            stat = next(data.iter_stat_batches(sys_idx))
            self.assertTrue((stat["atype"] >= 0).all())
        padded = self._training_batch(trainer)
        self.assertTrue((padded["atype"] < 0).any())
        self.assertEqual(padded["coord"].ndim, 3)
        self.assertEqual(padded["atype"].ndim, 2)
        self.assertNotIn("n_node", padded)
        self.assertEqual(padded["atype"].shape[1], 9)
        self.assertEqual(padded["coord"].shape[1], 9)
        self.assertEqual(padded["force"].shape[1], 9)
        np.testing.assert_array_equal(padded["force"][padded["atype"] < 0], 0.0)
        # Per-frame atom counts stay real, not padded.
        self.assertEqual(sorted(set(padded["natoms"][:, 0].tolist())), [6, 9])


class TestRaggedTrainingBatches(_TrainingDirectory):
    """Models supporting a flat node axis train without padding."""

    def _config_for_model(
        self,
        model: dict,
        loss: dict | None = None,
        *,
        lmdb_path: str | None = None,
    ) -> dict:
        config = _make_config(model=model, numb_steps=2)
        config["learning_rate"]["stop_lr"] = 3.5e-8
        if loss is not None:
            config["loss"] = loss
        training = config["training"]
        del training["validation_data"]
        training.update(disp_freq=1, save_freq=100)
        training["training_data"].update(
            systems=self.mixed_lmdb_path if lmdb_path is None else lmdb_path,
            batch_size="mix:27",
        )
        return resolve_training(config)[0]

    def _config(
        self, descriptor: dict, *, lmdb_path: str | None = None, **model_options: Any
    ) -> dict:
        return self._config_for_model(
            {
                "type_map": ["O", "H"],
                "descriptor": descriptor,
                "fitting_net": {
                    "neuron": [8, 8],
                    "precision": "float64",
                    "seed": 1,
                },
                "data_stat_nbatch": 1,
                **model_options,
            },
            lmdb_path=lmdb_path,
        )

    @staticmethod
    def _dpa1() -> dict:
        return {
            "type": "dpa1",
            "sel": 12,
            "rcut_smth": 0.5,
            "rcut": 3.0,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn_layer": 0,
            "precision": "float64",
            "seed": 1,
        }

    @staticmethod
    def _dpa4c() -> dict:
        return {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 16,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 1,
        }

    @staticmethod
    def _se_e2_a() -> dict:
        return {
            "type": "se_e2_a",
            "sel": [6, 12],
            "rcut_smth": 0.5,
            "rcut": 3.0,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "seed": 1,
        }

    @staticmethod
    def _dpa4_native_spin_model() -> dict:
        return {
            "type": "dpa4",
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4",
                "sel": 20,
                "rcut": 3.0,
                "channels": 8,
                "n_radial": 4,
                "lmax": 1,
                "mmax": 1,
                "n_blocks": 1,
                "precision": "float64",
                "seed": 1,
            },
            "fitting_net": {
                "type": "dpa4_ener",
                "neuron": [8],
                "precision": "float64",
                "seed": 1,
            },
            "spin": {"use_spin": [True, False], "scheme": "native"},
            "data_stat_nbatch": 1,
        }

    def _virtual_spin_model(self) -> dict:
        return {
            "type_map": ["O", "H"],
            "descriptor": self._se_e2_a(),
            "fitting_net": {
                "neuron": [8, 8],
                "precision": "float64",
                "seed": 1,
            },
            "spin": {
                "use_spin": [True, False],
                "virtual_scale": [0.314],
            },
            "data_stat_nbatch": 1,
        }

    @staticmethod
    def _spin_loss() -> dict:
        return {
            "type": "ener_spin",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_fr": 1000,
            "limit_pref_fr": 1,
            "start_pref_fm": 1000,
            "limit_pref_fm": 1,
        }

    def _run(self, config: dict) -> tuple[Trainer, dict]:
        """Run two updates and return the first training batch."""
        trainer = self._trainer(config)
        return trainer, self._training_batch(trainer)

    def _spin_config(self, model: dict) -> dict:
        path = os.path.abspath("mixed-spin.lmdb")
        _create_mixed_nloc_test_lmdb(path, include_spin=True, frames_per_size=1)
        return self._config_for_model(model, self._spin_loss(), lmdb_path=path)

    def test_min_pair_dist_filters_ragged_batches(self) -> None:
        """Removing a short pair drops exactly its frame and aligned node labels."""
        sizes = [6, 9, 9]
        frames = []
        expected = {}
        for index, nloc in enumerate(sizes):
            coord = np.zeros((nloc, 3))
            coord[:, 0] = np.arange(nloc)
            coord[:, 1] = index
            if index == 1:
                coord[1, 0] = 0.25
            force = np.arange(nloc * 3, dtype=float).reshape(nloc, 3) + 100 * index
            energy = float(index + 1)
            frame = _make_frame(nloc, index)
            frame["coords"] = _encode_array(coord)
            frame["energies"] = _encode_array(np.array(energy))
            frame["forces"] = _encode_array(force)
            frames.append(frame)
            if index != 1:
                expected[nloc] = coord, energy, force
        path = os.path.abspath("filtered.lmdb")
        write_mixed_lmdb(path, sizes, frames)
        config = self._config(self._dpa1(), lmdb_path=path)
        config["training"]["training_data"]["min_pair_dist"] = 0.5
        trainer = self._trainer(config)
        inputs, labels = trainer.next_batch()
        counts = inputs["n_node"].tolist()
        self.assertEqual(sorted(counts), [6, 9])
        self.assertEqual(inputs["atype"].shape, (15,))
        self.assertEqual(labels["pair_margin"].numel(), 2)
        self.assertTrue((labels["pair_margin"] >= 1).all())
        coords, energies, forces = zip(*(expected[n] for n in counts), strict=True)
        np.testing.assert_array_equal(inputs["coord"].cpu(), np.concatenate(coords))
        np.testing.assert_array_equal(labels["energy"].cpu().reshape(-1), energies)
        np.testing.assert_array_equal(labels["force"].cpu(), np.concatenate(forces))
        trainer.run()

    @unittest.skipUnless(DEVICE.type == "cuda", "requires CUDA streams")
    def test_side_stream_preserves_the_training_sequence(self) -> None:
        """The main stream consumes the queued graph and advances exactly once."""
        config = self._config(self._dpa1())
        config["training"]["neighbor_graph_method"] = "dense"
        trainer = self._trainer(config)
        task = trainer.tasks["Default"]
        data = task.training_data
        trainer.next_batch()
        progress = data.state_dict()
        prefetch = BatchPrefetch(data, task.model)
        self.addCleanup(prefetch.close)
        prefetch.submit()
        batch = prefetch.take()
        geometry = batch.inputs.pop("prepared_batch")
        next_progress = data.state_dict()
        data.load_state_dict(progress)
        expected = trainer.next_batch()
        self.assertEqual(next_progress, data.state_dict())
        torch.testing.assert_close(batch, expected)
        direct = expected.geometry(task.model)
        torch.testing.assert_close(geometry.graph.edge_index, direct.graph.edge_index)
        torch.testing.assert_close(geometry.graph.edge_vec, direct.graph.edge_vec)

    def test_full_neighborhood_trains_on_a_flat_node_axis(self) -> None:
        """DPA1 with full neighborhoods trains without padded rows."""
        _, batch = self._run(self._config(self._dpa1()))
        self.assertEqual(batch["coord"].ndim, 2)
        self.assertEqual(batch["atype"].ndim, 1)
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))
        self.assertTrue((batch["atype"] >= 0).all(), "nothing is padded")
        # Frame-level fields keep their frame axis.
        self.assertEqual(batch["energy"].shape[0], batch["n_node"].shape[0])

    def test_bridged_graph_model_trains_on_a_flat_node_axis(self) -> None:
        """A bridged model retains the full neighborhood's flat node axis.

        On the padded axis the sampler sorts the frames of a group by atom
        count, so a bridged model would train on batches of one system size
        each while the same learned model unbridged trains on shuffled ones.
        """
        config = self._config(self._dpa4c(), bridging_method="ZBL")
        trainer, batch = self._run(config)
        record = trainer.tasks["Default"].model.serialize()
        self.assertTrue(
            any(
                term["type"] == "inner_potential" and term["mode"] == "ZBL"
                for term in record["models"]
            )
        )
        nodes = int(batch["n_node"].sum())
        self.assertEqual(batch["coord"].shape, (nodes, 3))
        self.assertEqual(batch["force"].shape, (nodes, 3))
        self.assertEqual(batch["energy"].shape[0], len(batch["n_node"]))

    def test_loss_layout_and_hessian_contract(self) -> None:
        """Generalized forces need padding and both Hessian losses require labels."""
        config = self._config(self._dpa1())
        config["loss"].update(start_pref_h=2.0, limit_pref_h=2.0)
        with self.assertRaisesRegex(RuntimeError, "Required LMDB field 'hessian'"):
            trainer = self._trainer(config)
            trainer.tasks["Default"].training_data.get_batch()
        config = self._config(self._dpa1())
        config["loss"].update(start_pref_h=1.0, hvp={})
        with self.assertRaisesRegex(ValueError, "requires a Hessian"):
            trainer = self._trainer(config)
            trainer.tasks["Default"].training_data.get_batch()

        config = self._config(self._dpa1())
        config["loss"].update(
            start_pref_gf=1.0, limit_pref_gf=1.0, numb_generalized_coord=2
        )
        trainer = self._trainer(config)
        data = trainer.tasks["Default"].training_data
        self.assertFalse(data._reader.ragged_batches)

    def test_non_mixing_rule_keeps_the_rectangular_layout(self) -> None:
        """Model capability alone does not change established LMDB batches."""
        config = self._config(self._dpa1())
        config["training"]["training_data"]["batch_size"] = 2
        trainer = self._trainer(config)
        batch = trainer.tasks["Default"].training_data.get_batch()

        self.assertEqual(batch["coord"].ndim, 3)
        self.assertEqual(batch["atype"].ndim, 2)
        self.assertNotIn("n_node", batch)

    def test_compiled_graph_model_trains_on_a_flat_node_axis(self) -> None:
        """The compiled lower reads the flat axis too, so compiling changes nothing.

        Its trace is taken on a rectangular system, which would bake in
        ``N == nframes * nloc`` were the frame, node and edge counts not kept
        as independent symbols.
        """
        config = self._config(self._dpa1())
        config["training"]["enable_compile"] = True
        trainer, batch = self._run(config)
        self.assertTrue(trainer.tasks["Default"].executor._graphs)
        self.assertTrue((batch["atype"] >= 0).all())
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))

    def test_native_spin_trains_on_a_flat_node_axis(self) -> None:
        """Native spin carries moments and magnetic labels through ragged training."""
        _, batch = self._run(self._spin_config(self._dpa4_native_spin_model()))

        self.assertEqual(batch["coord"].ndim, 2)
        self.assertEqual(batch["spin"].shape, batch["coord"].shape)
        self.assertEqual(batch["force_mag"].shape, batch["coord"].shape)
        self.assertEqual(sorted(batch["n_node"]), [6, 9])
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))
        self.assertTrue((batch["atype"] >= 0).all())

    def test_virtual_spin_trains_on_a_rectangular_node_axis(self) -> None:
        """Virtual-atom spin keeps mixed-size training rectangular and masked."""
        _, batch = self._run(self._spin_config(self._virtual_spin_model()))

        self.assertEqual(batch["coord"].ndim, 3)
        self.assertEqual(batch["spin"].shape, batch["coord"].shape)
        self.assertEqual(batch["force_mag"].shape, batch["coord"].shape)
        self.assertNotIn("n_node", batch)
        self.assertEqual(sorted(batch["natoms"][:, 0]), [6, 9])
        padding = batch["atype"] < 0
        self.assertEqual(padding.sum(), 3)
        np.testing.assert_array_equal(batch["force_mag"][padding], 0)

    def test_layout_is_settled_before_the_pass_is_counted(self) -> None:
        """The six- and nine-atom frames fit mix:15 together only on a flat axis."""
        _create_mixed_nloc_test_lmdb("pair.lmdb", frames_per_size=1)
        config = self._config(self._dpa1(), lmdb_path="pair.lmdb")
        training = config["training"]
        del training["numb_steps"]
        training.update(numb_epoch=1.0, save_freq=1)
        training["training_data"]["batch_size"] = "mix:15"
        training["validation_data"] = dict(training["training_data"], numb_btch=1)

        full = self._trainer(copy.deepcopy(config))
        self.assertEqual(full.num_steps, 1)
        task = full.tasks["Default"]
        self.assertEqual(task.training_data.get_batch()["coord"].shape, (15, 3))
        task.model.atomic_model.descriptor.disable_graph_lower()
        torch.save(full.wrapper.state_dict(), "bounded.pt")

        source = TrainingSource.load(init_model="bounded.pt")
        bounded = self._trainer(copy.deepcopy(config), TrainingBindings(source=source))
        self.assertEqual(bounded.num_steps, 2)
        bounded.run()

        source = TrainingSource.load(restart_model="model.ckpt-1.pt")
        resumed = self._trainer(config, TrainingBindings(source=source))
        self.assertEqual((resumed.start_step, resumed.num_steps), (1, 2))
        batch = resumed.tasks["Default"].training_data.get_batch()
        self.assertEqual(batch["coord"].ndim, 3)
