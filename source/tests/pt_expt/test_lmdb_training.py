# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB-format dataset support for the pt_expt backend.

Covers:

- :class:`LmdbDataSystem.get_batch` returns numpy arrays in the shape that
  :func:`normalize_batch` consumes.
- ``get_trainer()`` routes an LMDB ``systems`` path through
  :class:`LmdbDataSystem` and runs a few training steps.
"""

import copy
import gc
import os
import shutil
import tempfile
import unittest
import weakref
from contextlib import (
    nullcontext,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import lmdb
import msgpack
import numpy as np
import torch

import deepmd.utils.random as dp_random
from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.data.distance import (
    compute_min_pair_margin_batch,
    pair_half_thresholds,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.group import (
    GroupedDataSystem,
    iter_data_sources,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.system import (
    get_neighbor_stat_data,
)
from deepmd.dpmodel.batch import (
    normalize_batch,
    split_batch,
)
from deepmd.dpmodel.loss import (
    EnergyLoss,
)
from deepmd.dpmodel.stats.samples import (
    make_stat_input,
)
from deepmd.pt_expt.entrypoints.main import (
    _build_data_system,
    get_trainer,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train import (
    batches,
)
from deepmd.pt_expt.train.batches import (
    Batch,
    BatchPrefetch,
)
from deepmd.pt_expt.train.training import (
    Trainer,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)


def _encode_array(arr: np.ndarray) -> dict:
    return {
        "nd": None,
        "type": str(arr.dtype),
        "kind": "",
        "shape": list(arr.shape),
        "data": arr.tobytes(),
    }


def _make_frame(natoms: int, seed: int, *, include_spin: bool = False) -> dict:
    """Synthetic LMDB frame matching the on-disk schema used by LmdbDataReader."""
    rng = np.random.RandomState(seed)
    half = natoms // 2
    frame = {
        "atom_numbs": [half, natoms - half],
        "atom_names": ["O", "H"],
        "atom_types": _encode_array(
            np.array([0] * half + [1] * (natoms - half), dtype=np.int64)
        ),
        "orig": _encode_array(np.zeros(3, dtype=np.float64)),
        "cells": _encode_array((np.eye(3) * 10.0).astype(np.float64)),
        "coords": _encode_array((rng.rand(natoms, 3) * 10.0).astype(np.float64)),
        "energies": _encode_array(np.array(rng.randn(), dtype=np.float64)),
        "forces": _encode_array(rng.randn(natoms, 3).astype(np.float64)),
    }
    if include_spin:
        spin = rng.randn(natoms, 3).astype(np.float64)
        spin[half:] = 0.0
        force_mag = rng.randn(natoms, 3).astype(np.float64)
        force_mag[half:] = 0.0
        frame["spin"] = _encode_array(spin)
        frame["force_mag"] = _encode_array(force_mag)
    return frame


def _create_test_lmdb(path: str, nframes: int, natoms: int) -> None:
    """Write a minimal LMDB containing *nframes* frames of *natoms* atoms each."""
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    fmt = "012d"
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": fmt,
        "system_info": {
            "formula": f"O{natoms // 2}H{natoms - natoms // 2}",
            "natoms": [natoms // 2, natoms - natoms // 2],
            "nframes": nframes,
        },
    }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for i in range(nframes):
            key = format(i, fmt).encode()
            txn.put(key, msgpack.packb(_make_frame(natoms, i), use_bin_type=True))
    env.close()


def _create_charge_spin_lmdb(path: str, charge_spin: np.ndarray) -> None:
    """Write one frame whose stored condition is *charge_spin*."""
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    fmt = "012d"
    natoms = 6
    with env.begin(write=True) as txn:
        txn.put(
            b"__metadata__",
            msgpack.packb(
                {
                    "nframes": 1,
                    "frame_idx_fmt": fmt,
                    "system_info": {
                        "formula": "O3H3",
                        "natoms": [3, 3],
                        "nframes": 1,
                    },
                },
                use_bin_type=True,
            ),
        )
        frame = _make_frame(natoms, 0)
        frame["charge_spin"] = _encode_array(charge_spin.astype(np.float64))
        txn.put(format(0, fmt).encode(), msgpack.packb(frame, use_bin_type=True))
    env.close()


def _create_partially_labeled_lmdb(path: str, *, indexed: bool = False) -> None:
    """Write frames split between energy-only and force-only labels."""
    nframes = 4
    natoms = 6
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    fmt = "012d"
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": fmt,
        "system_info": {"natoms": [3, 3]},
        "frame_nlocs": [natoms] * nframes,
    }
    if indexed:
        metadata["label_availability"] = {
            "version": 1,
            "signatures": [["energy"], ["force"]],
            "frame_ids": bytes(index % 2 for index in range(nframes)),
        }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index in range(nframes):
            frame = _make_frame(natoms, index)
            if index % 2 == 0:
                frame.pop("forces")
            else:
                frame.pop("energies")
            txn.put(
                format(index, fmt).encode(),
                msgpack.packb(frame, use_bin_type=True),
            )
    env.close()


def _create_mixed_nloc_test_lmdb(
    path: str, *, include_spin: bool = False, frames_per_size: int = 5
) -> None:
    """Write equal numbers of six-atom and nine-atom frames."""
    frame_nlocs = [6] * frames_per_size + [9] * frames_per_size
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    fmt = "012d"
    metadata = {
        "nframes": len(frame_nlocs),
        "frame_idx_fmt": fmt,
        "frame_nlocs": frame_nlocs,
        "type_map": ["O", "H"],
        "system_info": {
            "formula": "mixed",
            "natoms": [3, 3],
            "nframes": len(frame_nlocs),
        },
    }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index, nloc in enumerate(frame_nlocs):
            key = format(index, fmt).encode()
            txn.put(
                key,
                msgpack.packb(
                    _make_frame(nloc, index, include_spin=include_spin),
                    use_bin_type=True,
                ),
            )
    env.close()


class TestLmdbDataSystemGetBatch(unittest.TestCase):
    """LmdbDataSystem.get_batch produces a numpy dict that normalize_batch accepts."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.lmdb_path = os.path.join(self.tmpdir, "test.lmdb")
        self.mixed_lmdb_path = os.path.join(self.tmpdir, "mixed.lmdb")
        _create_test_lmdb(self.lmdb_path, nframes=8, natoms=6)
        _create_mixed_nloc_test_lmdb(self.mixed_lmdb_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_prefetch_releases_failed_graph_before_retransfer(self) -> None:
        """Speculative allocations must be gone when the main thread retries."""
        data = Mock(spec=LmdbDataSystem)
        data.peek_batch.return_value = {"coord": np.zeros((1, 3))}
        allocated: list[weakref.ReferenceType[torch.Tensor]] = []

        def fail_graph(batch: Batch, model: torch.nn.Module) -> None:
            allocated.append(weakref.ref(batch.inputs["coord"]))
            raise torch.cuda.OutOfMemoryError("graph allocation failed")

        def transfer(raw: dict[str, Any], *, asynchronous: bool = False) -> Batch:
            if not asynchronous:
                self.assertEqual(len(allocated), 1)
                self.assertIsNone(allocated[0]())
            return Batch({"coord": torch.from_numpy(raw["coord"])}, {})

        with (
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "Event"),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(Batch, "geometry", fail_graph),
            patch.object(batches, "to_device", transfer),
        ):
            prefetch = BatchPrefetch(data, torch.nn.Identity())
            self.addCleanup(prefetch.close)
            if gc.isenabled():
                gc.disable()
                self.addCleanup(gc.enable)
            prefetch.submit()
            self.assertIsNotNone(prefetch.take())
        data.get_batch.assert_called_once_with()
        self.assertIsNone(prefetch.take_geometry())

    def test_peek_keeps_the_checkpoint_cursor(self) -> None:
        """Speculative decoding neither consumes a frame nor survives a rewind."""
        data = LmdbDataSystem(
            self.lmdb_path, ["O", "H"], batch_size=2, seed=3, num_workers=1
        )
        self.addCleanup(data.close)
        data.get_batch()
        before = data.state_dict()
        pending = data.peek_batch()
        self.assertIsNotNone(pending)
        self.assertEqual(before, data.state_dict())
        self.assertIs(data.get_batch(), pending)
        self.assertNotEqual(before, data.state_dict())
        data.peek_batch()
        data.load_state_dict(before)
        np.testing.assert_array_equal(data.get_batch()["coord"], pending["coord"])

    def test_unaddressable_charge_state_is_rejected(self) -> None:
        """An LMDB condition indexes the same tables, so it is checked too.

        The gathers behind ``charge_spin`` are unguarded, so a stored value
        that names no table row has to fail on the numpy batch rather than be
        truncated onto a neighbouring row inside the forward.
        """
        for state, message in (
            (np.array([[0.5, 1.0]]), "charge must be an integer"),
            (np.array([[0.0, 100.0]]), r"multiplicity must lie in \[0, 100\)"),
        ):
            with self.subTest(charge_spin=state.tolist()):
                path = os.path.join(self.tmpdir, f"cs{abs(hash(state.tobytes()))}.lmdb")
                _create_charge_spin_lmdb(path, state)
                ds = LmdbDataSystem(
                    lmdb_path=path, type_map=["O", "H"], batch_size=1, seed=0
                )
                with self.assertRaisesRegex(ValueError, message):
                    normalize_batch(ds.get_batch())

    def test_addressable_charge_state_survives_the_batch(self) -> None:
        path = os.path.join(self.tmpdir, "cs_ok.lmdb")
        _create_charge_spin_lmdb(path, np.array([[-1.0, 3.0]]))
        ds = LmdbDataSystem(lmdb_path=path, type_map=["O", "H"], batch_size=1, seed=0)
        norm = normalize_batch(ds.get_batch())
        np.testing.assert_allclose(
            np.reshape(norm["charge_spin"], (-1, 2)), [[-1.0, 3.0]]
        )

    def test_get_batch_shape_and_normalize(self) -> None:
        ds = LmdbDataSystem(
            lmdb_path=self.lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
        )
        ds.add_data_requirements(
            [
                DataRequirementItem(
                    "energy", ndof=1, atomic=False, must=False, high_prec=True
                )
            ]
        )
        batch = ds.get_batch()
        self.assertIn("find_energy", batch)
        # Required structural keys.
        for key in ("coord", "atype", "force", "energy", "natoms"):
            self.assertIn(key, batch, f"missing {key}")
        # NumPy arrays (not torch tensors) — pt_expt converts at the trainer
        # boundary.
        self.assertIsInstance(batch["coord"], np.ndarray)
        self.assertIsInstance(batch["atype"], np.ndarray)
        self.assertEqual(batch["coord"].shape, (2, 6, 3))
        self.assertEqual(batch["atype"].shape, (2, 6))
        self.assertEqual(batch["natoms"].shape, (2, 4))  # nloc, nloc, n_O, n_H

        # normalize_batch must accept the dict and produce input/label splits
        # without raising.
        norm = normalize_batch(batch)
        inputs, labels = split_batch(norm)
        self.assertIn("coord", inputs)
        self.assertIn("atype", inputs)
        self.assertIn("force", labels)
        self.assertIn("natoms", labels)

    def test_parallel_prefetch_matches_serial_order(self) -> None:
        """Worker processes preserve sampler order and numerical values."""
        serial = LmdbDataSystem(
            lmdb_path=self.lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=7,
            num_workers=0,
        )
        parallel = LmdbDataSystem(
            lmdb_path=self.lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=7,
            num_workers=2,
        )
        try:
            for _ in range(6):
                expected = serial.get_batch()
                actual = parallel.get_batch()
                self.assertEqual(actual["fid"], expected["fid"])
                for key, expected_value in expected.items():
                    actual_value = actual[key]
                    if isinstance(expected_value, np.ndarray):
                        np.testing.assert_array_equal(actual_value, expected_value)
                    else:
                        self.assertEqual(actual_value, expected_value)
                pending = parallel._batch_iterator._pending
                self.assertIsNotNone(pending)
                self.assertLessEqual(len(pending.futures), 2)
        finally:
            parallel.close()

    def test_data_requirements_freeze_after_first_read(self) -> None:
        """Batch schemas cannot change after a prefetched read."""
        ds = LmdbDataSystem(
            lmdb_path=self.lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
            num_workers=2,
        )
        ds.get_batch()
        with self.assertRaisesRegex(
            RuntimeError,
            "must be registered before reading",
        ):
            ds.add_data_requirements([DataRequirementItem("late_label", ndof=1)])

    def test_missing_mandatory_model_input_is_rejected(self) -> None:
        """A required model input cannot silently become a zero-filled batch."""
        ds = LmdbDataSystem(
            lmdb_path=self.lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
            num_workers=0,
        )
        ds.add_data_requirements(
            [DataRequirementItem("spin", 3, atomic=True, must=True)]
        )
        try:
            with self.assertRaisesRegex(
                RuntimeError,
                r"spin.*frame \d+.*test\.lmdb.*field is absent",
            ):
                ds.get_batch()
        finally:
            ds.close()

    def test_get_batch_iterates_past_end(self) -> None:
        """get_batch reseeds the sampler at the end of an epoch."""
        ds = LmdbDataSystem(
            lmdb_path=self.lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
        )
        # 8 frames / batch 2 = 4 batches per epoch; pull more than that.
        for _ in range(10):
            batch = ds.get_batch()
            self.assertEqual(batch["coord"].shape, (2, 6, 3))

    def test_distributed_batches_are_sharded_with_equal_epoch_lengths(self) -> None:
        """Ranks cover the global pass without advancing epochs at different steps."""
        systems = [
            LmdbDataSystem(
                lmdb_path=self.lmdb_path,
                type_map=["O", "H"],
                batch_size=3,
                seed=7,
                num_workers=0,
                rank=rank,
                world_size=2,
            )
            for rank in range(2)
        ]
        try:
            self.assertEqual([system.nbatches for system in systems], [[3], [3]])
            self.assertEqual([len(system._sampler) for system in systems], [2, 2])
            self.assertEqual(
                [system.get_batch_pass_length() for system in systems], [2, 2]
            )
            batches = [
                [system.get_batch()["fid"] for _ in range(len(system._sampler))]
                for system in systems
            ]
        finally:
            for system in systems:
                system.close()

        self.assertFalse(set(batches[0][0]) & set(batches[1][0]))
        observed = {
            frame_id
            for rank_batches in batches
            for batch in rank_batches
            for frame_id in batch
        }
        self.assertEqual(observed, set(range(8)))

    def test_ragged_filter_uses_the_consumed_pass_length(self) -> None:
        """Prefetching a shorter pass does not hide the current pass's last frame."""
        from ..common.dpmodel.test_lmdb_data import (
            _create_mixed_nloc_lmdb,
        )

        path = _create_mixed_nloc_lmdb(os.path.join(self.tmpdir, "filter-pass.lmdb"))
        with lmdb.open(path) as database, database.begin(write=True) as txn:
            for index in range(10):
                key = format(index, "012d").encode()
                frame = msgpack.unpackb(txn.get(key), raw=False)
                natoms = frame["coords"]["shape"][0]
                coord = np.zeros((natoms, 3))
                if index == 3:
                    coord[:, 0] = np.arange(natoms)
                frame["coords"] = _encode_array(coord)
                frame["cells"] = _encode_array(20.0 * np.eye(3))
                txn.put(key, msgpack.packb(frame, use_bin_type=True))

        for num_workers in (0, 2):
            with self.subTest(num_workers=num_workers):
                data = LmdbDataSystem(
                    path, ["O", "H"], "mix:24", seed=1, num_workers=num_workers
                )
                data.use_ragged_batches(True)
                data.add_data_requirements(
                    [
                        DataRequirementItem(
                            "pair_margin", 1, default=0.5, source_policy="derived"
                        )
                    ]
                )
                trainer = Trainer.__new__(Trainer)
                trainer.multi_task = False
                trainer.world_size = 1
                trainer.training_data_by_task = {"Default": data}
                trainer.pair_filter_enabled_by_task = {"Default": True}
                try:
                    # This shuffle packs five batches and leaves frame 3 last;
                    # the following shuffle packs four batches.
                    self.assertEqual(data.get_batch_pass_length(), 5)
                    with patch.object(
                        data, "get_batch", wraps=data.get_batch
                    ) as get_batch:
                        _, labels = trainer.get_data(is_train=True)
                    self.assertEqual(get_batch.call_count, 5)
                    self.assertEqual(labels["pair_margin"].numel(), 1)
                    self.assertGreaterEqual(float(labels["pair_margin"].item()), 1.0)
                    self.assertEqual(data.get_batch_pass_length(), 5)
                    data.get_batch()
                    self.assertEqual(data.get_batch_pass_length(), 4)
                    if num_workers > 1:
                        self.assertTrue(data._batch_iterator.started)
                finally:
                    data.close()

    def test_default_atom_pref_does_not_partition_training_data(self) -> None:
        """OC20-style unit defaults keep mixed atom_pref frames compatible."""
        path = os.path.join(self.tmpdir, "default_atom_pref.lmdb")
        _create_test_lmdb(path, nframes=8, natoms=6)
        environment = lmdb.open(path, readonly=False, lock=False)
        with environment.begin(write=True) as transaction:
            for index in range(0, 8, 2):
                key = format(index, "012d").encode()
                frame = msgpack.unpackb(transaction.get(key), raw=False)
                frame["atom_pref"] = _encode_array(np.full(6, 2.0))
                transaction.put(key, msgpack.packb(frame, use_bin_type=True))
        environment.close()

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
            self.assertEqual(len(ds._stat_groups), 1)
            batch = ds._reader.decode_batch([0, 1])
            np.testing.assert_array_equal(batch["atom_pref"][0], np.full(18, 2.0))
            np.testing.assert_array_equal(batch["atom_pref"][1], np.ones(18))
            self.assertEqual(float(batch["find_atom_pref"]), 1.0)
            model_output = {
                "energy": np.zeros_like(batch["energy"]),
                "force": np.zeros_like(batch["force"]),
                "virial": np.zeros_like(batch["virial"]),
                "atom_energy": np.zeros((2, 6, 1), dtype=batch["energy"].dtype),
            }
            loss_value, metrics = loss.call(0.002, 6, model_output, batch)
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
                loss_value, metrics = loss.call(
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
        from deepmd.data.fields import (
            DataRequirementItem,
        )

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

    def test_validation_and_neighbor_stats_use_filtered_keys(self) -> None:
        """Discarded frames have a different boundary condition and no Hessian."""
        path = os.path.join(self.tmpdir, "filtered.lmdb")
        nlocs = [4, 3, 4, 3, 4, 3]
        with lmdb.open(path) as database, database.begin(write=True) as txn:
            meta = {"nframes": len(nlocs), "frame_nlocs": nlocs}
            txn.put(b"__metadata__", msgpack.packb(meta))
            for index, nloc in enumerate(nlocs):
                frame = _make_frame(nloc, index)
                if nloc == 3:
                    frame["hessian"] = _encode_array(np.eye(9) * index)
                else:
                    del frame["cells"]
                txn.put(f"{index:012d}".encode(), msgpack.packb(frame))

        config = {"systems": path, "batch_size": "filter:3"}
        data = _build_data_system(config, ["O", "H"])
        self.addCleanup(data.close)
        data.add_data_requirements(
            [DataRequirementItem("hessian", 1, must=True, special_shape="hessian")]
        )
        (view,) = data.data_systems
        self.assertTrue(view.pbc)
        np.testing.assert_array_equal(view.get_test()["hessian"][:, 0], [1, 3, 5])
        stats = get_neighbor_stat_data(config, ["O", "H"])
        self.assertEqual([system.get_natoms() for system in stats.data_systems], [3])

    def test_stat_input_partitions_mixed_nloc_batches(self) -> None:
        """Statistics expose each atom-count group as one logical system."""
        ds = LmdbDataSystem(
            lmdb_path=self.mixed_lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
        )

        self.assertEqual(ds.get_nsystems(), 1)
        self.assertEqual(ds.get_stat_nsystems(), 2)
        sampled = make_stat_input(ds, nbatches=10)

        self.assertEqual(len(sampled), 2)
        self.assertEqual(
            sorted(sample["atype"].shape for sample in sampled),
            [(5, 6), (5, 9)],
        )

    def test_stat_input_limits_batches_per_nloc_group(self) -> None:
        """Statistics honor the requested batch cap for every nloc group."""
        ds = LmdbDataSystem(
            lmdb_path=self.mixed_lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
        )

        sampled = make_stat_input(ds, nbatches=2)

        self.assertEqual(
            sorted(sample["atype"].shape for sample in sampled),
            [(4, 6), (4, 9)],
        )

    def test_stat_batches_restart_after_non_divisible_pass(self) -> None:
        """Statistical batches restart after including a partial tail batch."""
        ds = LmdbDataSystem(
            lmdb_path=self.mixed_lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
        )

        for sys_idx, nloc in enumerate((6, 9)):
            self.assertEqual(ds.get_stat_numb_batches(sys_idx), 3)
            shapes = [ds.get_stat_batch(sys_idx)["atype"].shape for _ in range(4)]
            self.assertEqual(
                shapes,
                [(2, nloc), (2, nloc), (1, nloc), (2, nloc)],
            )


class TestLmdbDatasetGroups(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.first = os.path.join(self.directory, "first.lmdb")
        self.parent = os.path.join(self.directory, "nested")
        os.mkdir(self.parent)
        self.second = os.path.join(self.parent, "second.lmdb")
        _create_test_lmdb(self.first, nframes=2, natoms=6)
        _create_test_lmdb(self.second, nframes=8, natoms=8)
        workers = patch.dict(os.environ, {"DP_LMDB_NUM_WORKERS": "0"})
        workers.start()
        self.addCleanup(workers.stop)

    def test_unseeded_distributed_groups_share_source_choices(self) -> None:
        sequences = []
        for rank in range(2):
            dp_random.seed(17 + rank)
            data = _build_data_system(
                {
                    "systems": [self.first, self.second],
                    "batch_size": 1,
                    "auto_prob": "prob_uniform",
                },
                ["O", "H"],
                rank=rank,
                world_size=2,
            )
            self.addCleanup(data.close)
            sequences.append([data.get_batch()["coord"].shape[1] for _ in range(24)])
        self.assertEqual(sequences[0], sequences[1])

    def test_multiple_paths_and_recursive_parent_use_flat_sampling(self) -> None:
        for systems in ([self.first, self.parent], self.directory):
            with self.subTest(systems=systems):
                data = _build_data_system(
                    {"systems": systems, "batch_size": 1, "auto_prob": "prob_sys_size"},
                    ["O", "H"],
                    seed=0,
                )
                self.addCleanup(data.close)
                self.assertIsInstance(data, GroupedDataSystem)
                np.testing.assert_allclose(data.sys_probs, [0.2, 0.8])
                shapes = {data.get_batch()["coord"].shape[1] for _ in range(20)}
                self.assertEqual(shapes, {6, 8})

    def test_task_policy_uses_grouped_epoch_lengths(self):
        from deepmd.dpmodel.train.schedule import (
            resolve_step_schedule,
        )

        trainer = Trainer.__new__(Trainer)
        trainer.world_size = 1
        trainer.training_data_by_task = {
            "group": _build_data_system(
                [
                    {"systems": self.first, "batch_size": 1, "prob": 0.5},
                    {"systems": self.second, "batch_size": 2, "prob": 0.5},
                ],
                ["O", "H"],
            ),
            "single": _build_data_system(
                {"systems": self.first, "batch_size": 1}, ["O", "H"]
            ),
        }
        for data in trainer.training_data_by_task.values():
            self.addCleanup(data.close)
        schedule = resolve_step_schedule(
            {"numb_steps": 10, "model_prob_policy": "epoch_length"},
            multi_task=True,
            model_keys=["group", "single"],
            training_data=trainer.training_data_by_task,
            epoch_length=trainer._epoch_length,
        )
        np.testing.assert_allclose(schedule.model_prob, [0.8, 0.2])

    def test_group_probability_and_statistics_keep_sources_separate(self) -> None:
        data = _build_data_system(
            [
                {"systems": self.first, "batch_size": 1, "prob": 0.6},
                {"systems": self.parent, "batch_size": 2, "prob": 0.4},
            ],
            ["O", "H"],
            seed=0,
        )
        self.addCleanup(data.close)
        np.testing.assert_allclose(data.sys_probs, [0.6, 0.4])
        samples = make_stat_input(data, 1)
        self.assertEqual(len(samples), 2)
        self.assertEqual([sample["coord"].shape[1] for sample in samples], [6, 8])
        self.assertEqual([sample["coord"].shape[0] for sample in samples], [1, 2])

    def test_full_validation_caches_each_lmdb_separately(self) -> None:
        data = _build_data_system(
            {"systems": [self.first, self.second], "batch_size": 1}, ["O", "H"]
        )
        self.addCleanup(data.close)
        sources = list(iter_data_sources(data))
        first = [view for source in sources for view in source.data_systems]
        second = [view for source in sources for view in source.data_systems]
        self.assertEqual(len(first), 2)
        for cached, repeated in zip(first, second, strict=True):
            self.assertIs(cached, repeated)
        self.assertEqual(
            [system.get_test()["coord"].shape[0] for system in second], [2, 8]
        )

    def test_distributed_epoch_accounts_for_each_leaf_padding(self) -> None:
        paths = [
            os.path.join(self.directory, f"tiny_{index}.lmdb") for index in range(2)
        ]
        for path in paths:
            _create_test_lmdb(path, nframes=1, natoms=6)
        for rank in (0, 1):
            data = _build_data_system(
                {"systems": paths, "batch_size": 1},
                ["O", "H"],
                seed=0,
                rank=rank,
                world_size=2,
            )
            self.addCleanup(data.close)
            trainer = Trainer.__new__(Trainer)
            trainer.training_data_by_task = {"Default": data}
            trainer.world_size = 2
            self.assertEqual(trainer._epoch_length("Default"), 2)

    def test_neighbor_statistics_visit_both_lmdbs(self) -> None:
        data = get_neighbor_stat_data(
            {"systems": [self.first, self.parent], "batch_size": 1}, ["O", "H"]
        )
        self.assertEqual(data.get_ntypes(), 2)
        self.assertEqual([system.get_natoms() for system in data.data_systems], [6, 8])


class TestLmdbTrainingLoop(unittest.TestCase):
    """End-to-end: get_trainer routes an LMDB path and runs training steps."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.lmdb_path = os.path.join(cls.tmpdir, "train.lmdb")
        cls.mixed_lmdb_path = os.path.join(cls.tmpdir, "mixed.lmdb")
        cls.val_lmdb_path = os.path.join(cls.tmpdir, "val.lmdb")
        _create_test_lmdb(cls.lmdb_path, nframes=8, natoms=6)
        _create_mixed_nloc_test_lmdb(cls.mixed_lmdb_path)
        _create_test_lmdb(cls.val_lmdb_path, nframes=4, natoms=6)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _make_lmdb_config(self, numb_steps: int = 3) -> dict:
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
                    "systems": self.lmdb_path,
                    "batch_size": 1,
                },
                "validation_data": {
                    "systems": self.val_lmdb_path,
                    "batch_size": 1,
                    "numb_btch": 1,
                },
                "numb_steps": numb_steps,
                "seed": 10,
                "disp_file": "lcurve.out",
                "disp_freq": numb_steps,
                "save_freq": numb_steps,
            },
        }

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
        config = normalize(update_deepmd_input(config, warning=False))
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            trainer = get_trainer(config)
            np.testing.assert_allclose(trainer.training_data.sys_probs, [0.6, 0.4])
            trainer.run()
        finally:
            os.chdir(cwd)

    def test_numb_epoch_counts_passes_over_the_lmdb(self) -> None:
        """One epoch is one pass over the frames of the LMDB."""
        config = self._make_lmdb_config()
        del config["training"]["numb_steps"]
        config["training"]["numb_epoch"] = 2.0
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            trainer = get_trainer(config)
        finally:
            os.chdir(cwd)

        # train.lmdb holds eight frames, read one frame per batch.
        self.assertEqual(trainer.num_steps, 2 * 8)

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
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            trainer = get_trainer(config)
        finally:
            os.chdir(cwd)

        data = trainer.training_data
        self.assertTrue(data._reader.mixed_nloc)
        self.assertEqual(trainer.num_steps, 3 * data.nbatches[0])

    def test_training_closes_parallel_lmdb_pipeline(self) -> None:
        """Trainer shutdown releases spawned decoder processes."""
        config = self._make_lmdb_config(numb_steps=2)
        config["training"]["training_data"]["batch_size"] = 2
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            with patch.dict(os.environ, {"DP_LMDB_NUM_WORKERS": "2"}):
                trainer = get_trainer(config)
                trainer.run()
            self.assertTrue(trainer.training_data._batch_iterator.closed)
            self.assertIsNone(trainer.training_data._batch_iterator._pool)
            self.assertTrue(trainer.training_data._reader.closed)
        finally:
            os.chdir(cwd)

    def test_mixed_nloc_statistics_and_training(self) -> None:
        """Trainer computes statistics and trains across fixed-nloc batches."""
        config = self._make_lmdb_config(numb_steps=2)
        config["model"]["data_stat_nbatch"] = 10
        config["training"]["training_data"]["systems"] = self.mixed_lmdb_path
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        with tempfile.TemporaryDirectory(dir=self.tmpdir) as run_dir:
            cwd = os.getcwd()
            os.chdir(run_dir)
            try:
                trainer = get_trainer(config)
                self.assertIsInstance(trainer.training_data, LmdbDataSystem)
                self.assertEqual(trainer.training_data.get_nsystems(), 1)
                self.assertEqual(trainer.training_data.get_stat_nsystems(), 2)
                trainer.run()
            finally:
                os.chdir(cwd)

    def test_mix_batch_size_trains_on_padded_batches(self) -> None:
        """``mix:N`` reaches the trainer and its padded batches train."""
        config = self._make_lmdb_config(numb_steps=2)
        config["model"]["data_stat_nbatch"] = 10
        config["training"]["training_data"]["systems"] = self.mixed_lmdb_path
        # The fixture holds five 6-atom and five 9-atom frames; this budget
        # puts a batch boundary inside the atom-count-sorted run, so at least
        # one batch spans both sizes and is padded.
        config["training"]["training_data"]["batch_size"] = "mix:27"
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        with tempfile.TemporaryDirectory(dir=self.tmpdir) as run_dir:
            cwd = os.getcwd()
            os.chdir(run_dir)
            try:
                trainer = get_trainer(config)
                data = trainer.training_data
                self.assertTrue(data._reader.mixed_nloc)
                # Statistics keep their own fixed-nloc view, so padding never
                # reaches the per-type accumulators.
                self.assertEqual(data.get_stat_nsystems(), 2)
                for sys_idx in range(data.get_stat_nsystems()):
                    stat = data.get_stat_batch(sys_idx)
                    self.assertTrue((stat["atype"] >= 0).all())
                padded = next(
                    batch
                    for batch in (data.get_batch() for _ in range(10))
                    if (batch["atype"] < 0).any()
                )
                self.assertEqual(padded["atype"].shape[1], 9)
                self.assertEqual(padded["coord"].shape[1], 9)
                self.assertEqual(padded["force"].shape[1], 9)
                np.testing.assert_array_equal(padded["force"][padded["atype"] < 0], 0.0)
                # Per-frame atom counts stay real, not padded.
                self.assertEqual(sorted(set(padded["natoms"][:, 0].tolist())), [6, 9])
                trainer.run()
            finally:
                os.chdir(cwd)


class TestRaggedTrainingBatches(unittest.TestCase):
    """A model reading a flat node axis is fed one, with nothing padded."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir)
        self.lmdb_path = os.path.join(self.tmpdir, "mixed.lmdb")
        self.spin_lmdb_path = os.path.join(self.tmpdir, "mixed-spin.lmdb")
        _create_mixed_nloc_test_lmdb(self.lmdb_path)
        _create_mixed_nloc_test_lmdb(self.spin_lmdb_path, include_spin=True)

    def _config_for_model(
        self,
        model: dict,
        loss: dict,
        *,
        lmdb_path: str | None = None,
    ) -> dict:
        config = {
            "model": model,
            "learning_rate": {
                "type": "exp",
                "decay_steps": 500,
                "start_lr": 1e-3,
                "stop_lr": 3.5e-8,
            },
            "loss": loss,
            "training": {
                "training_data": {
                    "systems": self.lmdb_path if lmdb_path is None else lmdb_path,
                    "batch_size": "mix:27",
                },
                "numb_steps": 2,
                "seed": 10,
                "disp_file": "lcurve.out",
                "disp_freq": 1,
                "save_freq": 100,
            },
        }
        return normalize(update_deepmd_input(config, warning=False))

    def _config(self, descriptor: dict, **model_options: Any) -> dict:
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
            {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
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

    def _run(self, descriptor: dict, *, compile: bool = False):
        """Train two steps and return the trainer plus one drawn batch."""
        config = self._config(descriptor)
        config["training"]["enable_compile"] = compile
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            trainer = get_trainer(config)
            self.addCleanup(trainer._close_data_systems)
            batch = trainer.training_data.get_batch()
            trainer.run()
            return trainer, batch
        finally:
            os.chdir(cwd)

    def _run_spin(self, model: dict):
        """Train a spin model for two mixed-size steps and return one batch."""
        config = self._config_for_model(
            model,
            self._spin_loss(),
            lmdb_path=self.spin_lmdb_path,
        )
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            trainer = get_trainer(config)
            self.addCleanup(trainer._close_data_systems)
            batch = trainer.training_data.get_batch()
            trainer.run()
            return trainer, batch
        finally:
            os.chdir(cwd)

    def test_min_pair_dist_filters_ragged_batches(self) -> None:
        """Too-close frames leave a ragged batch together with their atoms."""
        config = self._config(self._dpa1())
        config["training"]["training_data"]["min_pair_dist"] = 1.0e-3
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            # A frame that clears its window carries a margin it reaches
            # rather than its minimum, so the distances that set a splitting
            # threshold are measured on the geometry itself. A unit pair
            # threshold makes each margin the minimum pair distance in Å.
            probe = get_trainer(copy.deepcopy(config))
            self.addCleanup(probe._close_data_systems)
            batch = probe.training_data.get_batch()
            distances = compute_min_pair_margin_batch(
                np.asarray(batch["coord"]),
                np.asarray(batch["box"]),
                np.asarray(batch["atype"]),
                pair_half_thresholds(1.0, 2),
                n_node=np.asarray(batch["n_node"]),
            )
            threshold = float(np.median(distances))
            self.assertTrue((distances < threshold).any())

            config["training"]["training_data"]["min_pair_dist"] = threshold
            trainer = get_trainer(copy.deepcopy(config))
            self.addCleanup(trainer._close_data_systems)
            self.assertTrue(trainer.training_data._reader.ragged_batches)
            dropped = False
            for _ in range(6):
                input_dict, label_dict = trainer.get_data(is_train=True)
                kept = label_dict["pair_margin"].reshape(-1)
                nframes = input_dict["n_node"].shape[0]
                nnodes = int(input_dict["n_node"].sum())
                self.assertTrue(bool((kept >= 1.0).all()))
                self.assertEqual(kept.numel(), nframes)
                self.assertEqual(label_dict["energy"].shape[0], nframes)
                self.assertEqual(input_dict["coord"].shape[0], nnodes)
                self.assertEqual(input_dict["atype"].shape[0], nnodes)
                self.assertEqual(label_dict["force"].shape[0], nnodes)
                # `mix:27` packs three frames unless the filter removes one.
                dropped = dropped or nframes < 3
            self.assertTrue(dropped)
            trainer.run()
        finally:
            os.chdir(cwd)

    @unittest.skipUnless(DEVICE.type == "cuda", "requires CUDA streams")
    def test_side_stream_preserves_the_training_sequence(self) -> None:
        """The main stream consumes the queued graph and advances exactly once."""
        config = self._config(self._dpa1())
        config["training"]["neighbor_graph_method"] = "dense"
        trainer = get_trainer(config)
        self.addCleanup(trainer._close_data_systems)
        data = trainer.training_data
        trainer.get_data()
        progress = data.state_dict()
        prefetch = BatchPrefetch(data, trainer.model)
        self.addCleanup(prefetch.close)
        prefetch.submit()
        batch = prefetch.take()
        geometry = prefetch.take_geometry()
        next_progress = data.state_dict()
        data.load_state_dict(progress)
        expected = trainer.get_data()
        self.assertEqual(next_progress, data.state_dict())
        torch.testing.assert_close(batch, expected)
        direct = expected.geometry(trainer.model)
        torch.testing.assert_close(geometry.graph.edge_index, direct.graph.edge_index)
        torch.testing.assert_close(geometry.graph.edge_vec, direct.graph.edge_vec)

    @unittest.skipUnless(
        DEVICE.type == "cuda"
        and torch.version.hip is None
        and getattr(torch.version, "musa", None) is None,
        "requires NVIDIA CUDA",
    )
    def test_cuda_graph_lmdb_prefetch(self) -> None:
        """Queue the next batch outside capture while still overlapping replay."""
        config = self._config(self._dpa4c())
        config["model"]["descriptor"].update(precision="float32", use_amp=False)
        config["model"]["fitting_net"]["precision"] = "float32"
        config["training"].update(
            enable_cuda_graph=True,
            numb_steps=24,
            disp_freq=24,
            disp_avg=True,
            save_ckpt=os.path.join(self.tmpdir, "replay.ckpt"),
            disp_file=os.path.join(self.tmpdir, "replay.out"),
        )
        trainer = get_trainer(config)
        graph = trainer.graph_policy
        self.assertIsNotNone(graph)
        begin = torch.cuda.CUDAGraph.capture_begin
        take = BatchPrefetch.take_geometry
        geometries = []

        def record(capture, *args, **kwargs):
            self.assertIsNone(trainer._prefetch._pending)
            return begin(capture, *args, **kwargs)

        def consume(prefetch):
            geometry = take(prefetch)
            geometries.append(geometry is not None)
            return geometry

        with (
            patch.object(BatchPrefetch, "can_overlap", True),
            patch.object(BatchPrefetch, "take_geometry", consume),
            patch.object(torch.cuda.CUDAGraph, "capture_begin", record),
        ):
            trainer.run()
        self.assertTrue(any(geometries))
        self.assertGreater(graph.hits, 0)
        self.assertFalse(graph.graphs)

    def test_graph_model_trains_on_a_flat_node_axis(self) -> None:
        """DPA1 reads a graph lower, so its batches carry no padded row."""
        trainer, batch = self._run(self._dpa1())
        self.assertTrue(trainer.training_data._reader.ragged_batches)
        self.assertEqual(batch["coord"].ndim, 2)
        self.assertEqual(batch["atype"].ndim, 1)
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))
        self.assertTrue((batch["atype"] >= 0).all(), "nothing is padded")
        # Frame-level fields keep their frame axis.
        self.assertEqual(batch["energy"].shape[0], batch["n_node"].shape[0])

    def test_bridged_graph_model_trains_on_a_flat_node_axis(self) -> None:
        """A composition of graph-capable children takes the flat axis as well.

        On the padded axis the sampler sorts the frames of a group by atom
        count, so a bridged model would train on batches of one system size
        each while the same learned model unbridged trains on shuffled ones.
        """
        config = self._config(self._dpa4c(), bridging_method="ZBL")
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            trainer = get_trainer(config)
            self.addCleanup(trainer._close_data_systems)
            batch = trainer.training_data.get_batch()
            trainer.run()
        finally:
            os.chdir(cwd)

        self.assertEqual(
            type(trainer.wrapper.model["Default"]).__name__, "LinearEnergyModel"
        )
        self.assertTrue(trainer.training_data._reader.ragged_batches)
        self.assertEqual(batch["coord"].ndim, 2)
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))

    def test_loss_layout_and_hessian_contract(self) -> None:
        """Generalized forces need padding and both Hessian losses require labels."""
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            config = self._config(self._dpa1())
            config["loss"].update(start_pref_h=2.0, limit_pref_h=2.0)
            with self.assertRaisesRegex(RuntimeError, "Required LMDB field 'hessian'"):
                trainer = get_trainer(config)
                self.addCleanup(trainer._close_data_systems)
                trainer.training_data.get_batch()
            config = self._config(self._dpa1())
            config["loss"].update(start_pref_h=1.0, hvp={})
            with self.assertRaisesRegex(ValueError, "requires a Hessian"):
                trainer = get_trainer(config)
                self.addCleanup(trainer._close_data_systems)
                trainer.training_data.get_batch()

            config = self._config(self._dpa1())
            config["loss"].update(
                start_pref_gf=1.0, limit_pref_gf=1.0, numb_generalized_coord=2
            )
            trainer = get_trainer(config)
            self.addCleanup(trainer._close_data_systems)
            self.assertFalse(trainer.training_data._reader.ragged_batches)
        finally:
            os.chdir(cwd)

    def test_non_mixing_rule_keeps_the_rectangular_layout(self) -> None:
        """Model capability alone does not change established LMDB batches."""
        config = self._config(self._dpa1())
        config["training"]["training_data"]["batch_size"] = 2
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        try:
            trainer = get_trainer(config)
            self.addCleanup(trainer._close_data_systems)
            batch = trainer.training_data.get_batch()
        finally:
            os.chdir(cwd)

        self.assertFalse(trainer.training_data._reader.ragged_batches)
        self.assertEqual(batch["coord"].ndim, 3)
        self.assertEqual(batch["atype"].ndim, 2)
        self.assertNotIn("n_node", batch)

    @REQUIRES_SUPPORTED_COMPILE
    def test_compiled_graph_model_trains_on_a_flat_node_axis(self) -> None:
        """The compiled lower reads the flat axis too, so compiling changes nothing.

        Its trace is taken on a rectangular system, which would bake in
        ``N == nframes * nloc`` were the frame, node and edge counts not kept
        as independent symbols.
        """
        trainer, batch = self._run(self._dpa1(), compile=True)
        self.assertTrue(trainer.wrapper.executors["Default"]._graphs)
        self.assertTrue((batch["atype"] >= 0).all())
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))

    def test_native_spin_trains_on_a_flat_node_axis(self) -> None:
        """Native spin carries moments and magnetic labels through ragged training."""
        trainer, batch = self._run_spin(self._dpa4_native_spin_model())

        self.assertTrue(trainer.training_data._reader.ragged_batches)
        self.assertEqual(batch["coord"].ndim, 2)
        self.assertEqual(batch["spin"].shape, batch["coord"].shape)
        self.assertEqual(batch["force_mag"].shape, batch["coord"].shape)
        self.assertEqual(batch["coord"].shape[0], int(batch["n_node"].sum()))
        self.assertTrue((batch["atype"] >= 0).all())

    def test_virtual_spin_trains_on_a_rectangular_node_axis(self) -> None:
        """Virtual-atom spin keeps mixed-size training rectangular and masked."""
        trainer, batch = self._run_spin(self._virtual_spin_model())

        self.assertFalse(trainer.training_data._reader.ragged_batches)
        self.assertEqual(batch["coord"].ndim, 3)
        self.assertEqual(batch["spin"].shape, batch["coord"].shape)
        self.assertEqual(batch["force_mag"].shape, batch["coord"].shape)
        self.assertNotIn("n_node", batch)
        self.assertTrue((batch["atype"] < 0).any())

    def test_dense_model_keeps_padded_batches(self) -> None:
        """se_e2_a reads a rectangular node axis and must still be padded."""
        trainer, batch = self._run(self._se_e2_a())
        self.assertFalse(trainer.training_data._reader.ragged_batches)
        self.assertEqual(batch["coord"].ndim, 3)
        self.assertEqual(batch["atype"].ndim, 2)
        self.assertNotIn("n_node", batch)

    def test_layout_is_settled_before_the_pass_is_counted(self) -> None:
        """The six- and nine-atom frames fit mix:15 together only on a flat axis."""
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmpdir)
        _create_mixed_nloc_test_lmdb("pair.lmdb", frames_per_size=1)
        config = self._config(self._dpa1())
        training = config["training"]
        del training["numb_steps"]
        training.update(numb_epoch=1.0, save_freq=1)
        training["training_data"].update(systems="pair.lmdb", batch_size="mix:15")
        training["validation_data"] = dict(training["training_data"], numb_btch=1)

        graph = get_trainer(copy.deepcopy(config))
        self.addCleanup(graph._close_data_systems)
        self.assertEqual(graph.num_steps, 1)
        self.assertEqual(graph.training_data.get_batch()["coord"].shape, (15, 3))
        graph.model.atomic_model.descriptor.disable_graph_lower()
        torch.save(graph.wrapper.state_dict(), "dense.pt")

        dense = get_trainer(copy.deepcopy(config), init_model="dense.pt")
        self.addCleanup(dense._close_data_systems)
        self.assertEqual(dense.num_steps, 2)
        dense.run()

        resumed = get_trainer(config, restart_model="model.ckpt-1.pt")
        self.addCleanup(resumed._close_data_systems)
        self.assertEqual((resumed.start_step, resumed.num_steps), (1, 2))
        self.assertEqual(resumed.training_data.get_batch()["coord"].ndim, 3)


if __name__ == "__main__":
    unittest.main()
