# SPDX-License-Identifier: LGPL-3.0-or-later
"""Flat and padded LMDB batches during training and restart."""

import copy
import os
import unittest
from functools import (
    cached_property,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    TrainingBindings,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.native_spin import (
    native_spin_model,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa4c import (
    water_model,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.lmdb import (
    training_array,
    training_frame,
    write_mixed_lmdb,
)
from tests.cases.training.config import (
    _make_config,
    spin_loss,
)
from tests.integration.workflows.lmdb_training import (
    _TrainingDirectory,
)
from tests.support.training.compiled import (
    compare_training_step,
    paired_trainers,
)


def _create_mixed_nloc_test_lmdb(
    path: str, *, include_spin: bool = False, frames_per_size: int = 5
) -> None:
    """Write equal numbers of six-atom and nine-atom frames."""
    sizes = [6] * frames_per_size + [9] * frames_per_size
    frames = (
        training_frame(nloc, i, include_spin=include_spin)
        for i, nloc in enumerate(sizes)
    )
    write_mixed_lmdb(path, sizes, frames)


class _MixedBatches(_TrainingDirectory):
    @cached_property
    def mixed_lmdb_path(self) -> str:
        path = os.path.abspath("mixed.lmdb")
        _create_mixed_nloc_test_lmdb(path)
        return path

    def _training_batch(self, trainer: Trainer) -> dict:
        """Inspect the first batch actually consumed by the optimizer."""
        data = trainer.tasks["Default"].training_data
        get_batch = data.get_batch
        batches = []

        def observe() -> dict:
            batch = get_batch()
            if not batches:
                batches.append(batch)
            return batch

        parameters = [p for p in trainer.wrapper.parameters() if p.requires_grad]
        initial = [p.detach().clone() for p in parameters]
        with patch.object(data, "get_batch", observe):
            trainer.run()
        self.assertTrue(
            any(
                not torch.equal(p, before)
                for p, before in zip(parameters, initial, strict=True)
            )
        )
        return batches[0]


class TestLmdbTrainingLoop(_MixedBatches):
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
        config = self._make_lmdb_config(numb_steps=2, model=se_a_water_model())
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


class TestRaggedTrainingBatches(_MixedBatches):
    """Models supporting a flat node axis train without padding."""

    def _config(
        self,
        model: dict | None = None,
        loss: dict | None = None,
        *,
        lmdb_path: str | None = None,
    ) -> dict:
        config = _make_config(model=model, numb_steps=2)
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

    def _run(self, config: dict) -> tuple[Trainer, dict]:
        """Run two updates and return the first training batch."""
        trainer = self._trainer(config)
        return trainer, self._training_batch(trainer)

    def _spin_data(self) -> str:
        path = os.path.abspath("mixed-spin.lmdb")
        _create_mixed_nloc_test_lmdb(path, include_spin=True, frames_per_size=1)
        return path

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
            frame = training_frame(nloc, index)
            frame["coords"] = training_array(coord)
            frame["energies"] = training_array(np.array(energy))
            frame["forces"] = training_array(force)
            frames.append(frame)
            if index != 1:
                expected[nloc] = coord, energy, force
        path = os.path.abspath("filtered.lmdb")
        write_mixed_lmdb(path, sizes, frames)
        config = self._config(lmdb_path=path)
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

    @pytest.mark.cuda_ci
    @unittest.skipUnless(default_device().type == "cuda", "requires CUDA streams")
    def test_side_stream_preserves_the_training_sequence(self) -> None:
        """The main stream consumes the queued graph and advances exactly once."""
        config = self._config()
        config["training"].update(neighbor_graph_method="dense", numb_steps=3)
        trainer = self._trainer(config)
        task = trainer.tasks["Default"]
        data = task.training_data
        trainer.on_train_begin()
        # Calibrate the workspace on both sides of optimizer initialization.
        for step in range(2):
            self.assertTrue(trainer.train_step(task, step).step_applied)
        progress = data.state_dict()
        prefetch = trainer._prefetch
        assert prefetch is not None
        prefetch.submit()
        batch = trainer.next_batch()
        prepared = batch.inputs.pop("prepared_batch")
        self.assertIs(prepared.owner, task.training_evaluator)
        next_progress = data.state_dict()
        data.load_state_dict(progress)
        expected = trainer.next_batch()
        self.assertEqual(next_progress, data.state_dict())
        torch.testing.assert_close(batch, expected)
        queued = prepared.batch.graph
        direct = expected.geometry(task.training_evaluator).batch.graph
        torch.testing.assert_close(queued.edge_index, direct.edge_index)
        torch.testing.assert_close(queued.edge_vec, direct.edge_vec)

    def test_bridged_graph_model_trains_on_a_flat_node_axis(self) -> None:
        """A bridged model retains the full neighborhood's flat node axis.

        On the padded axis the sampler sorts the frames of a group by atom
        count, so a bridged model would train on batches of one system size
        each while the same learned model unbridged trains on shuffled ones.
        """
        config = self._config({**water_model(), "bridging_method": "ZBL"})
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
        config = self._config()
        config["loss"].update(start_pref_h=2.0, limit_pref_h=2.0)
        with self.assertRaisesRegex(RuntimeError, "Required LMDB field 'hessian'"):
            trainer = self._trainer(config)
            trainer.tasks["Default"].training_data.get_batch()
        config = self._config()
        config["loss"].update(start_pref_h=1.0, hvp={})
        with self.assertRaisesRegex(ValueError, "requires a Hessian"):
            trainer = self._trainer(config)
            trainer.tasks["Default"].training_data.get_batch()

        config = self._config()
        config["loss"].update(
            start_pref_gf=1.0, limit_pref_gf=1.0, numb_generalized_coord=2
        )
        trainer = self._trainer(config)
        data = trainer.tasks["Default"].training_data
        self.assertFalse(data._reader.ragged_batches)

    def test_non_mixing_rule_keeps_the_rectangular_layout(self) -> None:
        """Model capability alone does not change established LMDB batches."""
        config = self._config()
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
        path = "pair.lmdb"
        _create_mixed_nloc_test_lmdb(path, frames_per_size=1)
        config = self._config(SMALL_DPA1_CONFIG, lmdb_path=path)
        with paired_trainers(config) as (eager, compiled):
            for _ in range(2):
                inputs, labels = compiled.next_batch()
                self.assertEqual(sorted(inputs["n_node"].tolist()), [6, 9])
                self.assertEqual(inputs["coord"].shape, (15, 3))
                self.assertEqual(inputs["atype"].shape, (15,))
                self.assertTrue((inputs["atype"] >= 0).all())
                self.assertEqual(labels["energy"].shape[0], 2)
                compare_training_step(
                    compiled, eager, inputs, labels, outputs=("energy", "force")
                )

    def test_native_spin_trains_on_a_flat_node_axis(self) -> None:
        """Native spin carries moments and magnetic labels through ragged training."""
        model = native_spin_model(["O", "H"], rcut=3.0, sel=20)
        model["data_stat_nbatch"] = 1
        _, batch = self._run(
            self._config(model, spin_loss(), lmdb_path=self._spin_data())
        )

        self.assertEqual(batch["coord"].ndim, 2)
        self.assertEqual(batch["spin"].shape, batch["coord"].shape)
        self.assertEqual(batch["force_mag"].shape, batch["coord"].shape)
        self.assertEqual(sorted(batch["n_node"]), [6, 9])
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))
        self.assertTrue((batch["atype"] >= 0).all())

    def test_virtual_spin_trains_on_a_rectangular_node_axis(self) -> None:
        """Virtual-atom spin keeps mixed-size training rectangular and masked."""
        model = se_a_water_model()
        model["spin"] = {"use_spin": [True, False], "virtual_scale": [0.314]}
        config = self._config(model, spin_loss(), lmdb_path=self._spin_data())
        _, batch = self._run(config)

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
        config = self._config(SMALL_DPA1_CONFIG, lmdb_path="pair.lmdb")
        training = config["training"]
        del training["numb_steps"]
        training.update(numb_epoch=3.0, save_freq=1)
        training["training_data"]["batch_size"] = "mix:15"
        training["validation_data"] = dict(training["training_data"], numb_btch=1)

        full = self._trainer(copy.deepcopy(config))
        self.assertEqual(full.num_steps, 3)
        task = full.tasks["Default"]
        self.assertEqual(task.training_data.get_batch()["coord"].shape, (15, 3))
        task.model.atomic_model.descriptor.select_ranked_neighbors()
        torch.save(full.wrapper.state_dict(), "bounded.pt")

        source = TrainingSource.load(init_model="bounded.pt")
        bounded = self._trainer(copy.deepcopy(config), TrainingBindings(source=source))
        self.assertEqual(bounded.num_steps, 6)
        bounded.run()

        source = TrainingSource.load(restart_model="model.ckpt-5.pt")
        training["save_dir"] = "replay"
        resumed = self._trainer(config, TrainingBindings(source=source))
        self.assertEqual((resumed.start_step, resumed.num_steps), (5, 6))
        batch = resumed.tasks["Default"].training_data.get_batch()
        self.assertEqual(batch["coord"].ndim, 3)
