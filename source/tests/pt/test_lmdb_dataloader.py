# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for LmdbDataset (PyTorch wrapper) and related PT-specific features.

Pure dpmodel tests (LmdbDataReader, LmdbTestData, LmdbBatchSampler, type_map
remapping, auto_prob) live in source/tests/common/dpmodel/test_lmdb_data.py.
Consistency tests (dpmodel vs pt) live in source/tests/consistent/test_lmdb_data.py.
"""

import gc
import os
from itertools import (
    chain,
    islice,
    repeat,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import lmdb
import msgpack
import numpy as np
import pytest
import torch

from deepmd.dpmodel.train import (
    resolve_step_schedule,
)
from deepmd.dpmodel.utils import (
    lmdb_data,
)
from deepmd.dpmodel.utils.lmdb_data import (
    _ENV_CACHE,
    PHANTOM_ATOM_TYPE,
    DistributedLmdbBatchSampler,
    LmdbBatchSampler,
    LmdbDataReader,
    LmdbDecodeConfig,
    _decode_frame,
    _read_metadata,
    _remap_keys,
    merge_lmdb,
)
from deepmd.pt.loss.ener import (
    EnergyStdLoss,
)
from deepmd.pt.utils.dataloader import (
    create_dataloader,
    create_dataset,
)
from deepmd.pt.utils.lmdb_dataset import (
    LmdbBatchDataLoader,
    LmdbDataset,
    _collate_lmdb_batch,
)
from deepmd.pt.utils.stat import (
    make_stat_input,
)
from deepmd.pt_expt.utils.lmdb_dataset import (
    LmdbDataSystem,
)
from deepmd.utils.data import (
    DataRequirementItem,
)
from deepmd.utils.data_group import (
    iter_data_sources,
)
from deepmd.utils.data_system import (
    get_data,
)

from ..common.dpmodel.test_lmdb_data import (
    _create_mixed_sid_nloc_lmdb,
)


def _make_frame(natoms: int = 6, seed: int = 0) -> dict:
    """Create a synthetic frame dict as stored in LMDB."""
    rng = np.random.RandomState(seed)

    def _encode_array(arr: np.ndarray) -> dict:
        return {
            "nd": None,
            "type": str(arr.dtype),
            "kind": "",
            "shape": list(arr.shape),
            "data": arr.tobytes(),
        }

    return {
        "atom_numbs": [natoms // 2, natoms // 2],
        "atom_names": ["O", "H"],
        "atom_types": _encode_array(
            np.array([0] * (natoms // 2) + [1] * (natoms // 2), dtype=np.int64)
        ),
        "orig": _encode_array(np.zeros(3, dtype=np.float64)),
        "cells": _encode_array((np.eye(3) * 10.0).astype(np.float64)),
        "coords": _encode_array((rng.rand(natoms, 3) * 10.0).astype(np.float64)),
        "energies": _encode_array(np.array(rng.randn(), dtype=np.float64)),
        "forces": _encode_array(rng.randn(natoms, 3).astype(np.float64)),
    }


def _create_test_lmdb(path: str, nframes: int = 10, natoms: int = 6) -> None:
    """Create a minimal LMDB dataset for testing."""
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    fmt = "012d"
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": fmt,
        "system_info": {
            "formula": f"O{natoms // 2}H{natoms // 2}",
            "natoms": [natoms // 2, natoms // 2],
            "nframes": nframes,
        },
    }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for i in range(nframes):
            key = format(i, fmt).encode()
            frame = _make_frame(natoms=natoms, seed=i)
            txn.put(key, msgpack.packb(frame, use_bin_type=True))
    env.close()


def _create_partially_labeled_lmdb(path: str) -> None:
    """Create same-nloc frames with complementary energy/force labels."""
    nframes = 4
    natoms = 6
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        metadata = {
            "nframes": nframes,
            "frame_idx_fmt": "012d",
            "type_map": ["O", "H"],
            "system_info": {"natoms": [3, 3]},
            "frame_nlocs": [natoms] * nframes,
        }
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index in range(nframes):
            frame = _make_frame(natoms=natoms, seed=index)
            if index % 2 == 0:
                frame.pop("forces")
                frame["energies"]["data"] = np.array([2.0], dtype=np.float64).tobytes()
            else:
                frame.pop("energies")
                frame["forces"]["data"] = np.ones(
                    (natoms, 3), dtype=np.float64
                ).tobytes()
            txn.put(
                format(index, "012d").encode(),
                msgpack.packb(frame, use_bin_type=True),
            )
    env.close()


def _create_partially_virial_lmdb(path: str) -> None:
    """Create same-nloc frames that differ only by an unrequested virial."""
    nframes = 4
    natoms = 6
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        metadata = {
            "nframes": nframes,
            "frame_idx_fmt": "012d",
            "type_map": ["O", "H"],
            "system_info": {"natoms": [3, 3]},
            "frame_nlocs": [natoms] * nframes,
        }
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index in range(nframes):
            frame = _make_frame(natoms=natoms, seed=index)
            if index % 2 == 0:
                frame["virials"] = {
                    "nd": None,
                    "type": "float64",
                    "kind": "",
                    "shape": [3, 3],
                    "data": np.eye(3, dtype=np.float64).tobytes(),
                }
            txn.put(
                format(index, "012d").encode(),
                msgpack.packb(frame, use_bin_type=True),
            )
    env.close()


@pytest.fixture
def lmdb_dir(tmp_path):
    """Create a temporary LMDB dataset."""
    lmdb_path = str(tmp_path / "test.lmdb")
    _create_test_lmdb(lmdb_path, nframes=10, natoms=6)
    return lmdb_path


# ============================================================
# Internal helper functions
# ============================================================


class TestHelpers:
    """Test internal helper functions (dpmodel, but only tested here)."""

    def test_read_metadata(self, lmdb_dir):
        env = lmdb.open(lmdb_dir, readonly=True, lock=False)
        with env.begin() as txn:
            meta = _read_metadata(txn)
        assert meta["nframes"] == 10
        env.close()

    def test_read_metadata_missing(self, tmp_path):
        empty_path = str(tmp_path / "empty.lmdb")
        env = lmdb.open(empty_path, map_size=1024 * 1024)
        env.close()
        env = lmdb.open(empty_path, readonly=True, lock=False)
        with env.begin() as txn:
            with pytest.raises(ValueError, match="missing __metadata__"):
                _read_metadata(txn)
        env.close()

    def test_decode_frame(self, lmdb_dir):
        env = lmdb.open(lmdb_dir, readonly=True, lock=False)
        with env.begin() as txn:
            raw = txn.get(format(0, "012d").encode())
        frame = _decode_frame(raw)
        assert "coords" in frame
        assert isinstance(frame["coords"], np.ndarray)
        assert frame["coords"].shape == (6, 3)
        env.close()

    def test_remap_keys(self):
        frame = {
            "coords": np.zeros((3, 3)),
            "cells": np.zeros((3, 3)),
            "energies": np.array(1.0),
            "forces": np.zeros((3, 3)),
            "atom_types": np.array([0, 1, 0]),
            "custom_key": np.array([42.0]),
        }
        remapped = _remap_keys(frame)
        assert "coord" in remapped
        assert "box" in remapped
        assert "energy" in remapped
        assert "force" in remapped
        assert "atype" in remapped
        assert "custom_key" in remapped
        assert "coords" not in remapped


# ============================================================
# LmdbDataset (PT wrapper)
# ============================================================


class TestLmdbDataset:
    """Test LmdbDataset class."""

    def test_len(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert len(ds) == 10

    def test_getitem_keys(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        frame = ds[0]
        for key in ("coord", "box", "energy", "force", "atype", "natoms", "fid"):
            assert key in frame
        assert frame["find_energy"] == 1.0
        assert frame["find_force"] == 1.0
        # Metadata keys removed
        for key in ("atom_numbs", "atom_names", "orig"):
            assert key not in frame

    def test_getitem_shapes(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        frame = ds[0]
        assert frame["coord"].shape == (6, 3)
        assert frame["box"].shape == (9,)
        assert frame["energy"].shape == (1,)
        assert frame["force"].shape == (6, 3)
        assert frame["atype"].shape == (6,)
        assert frame["natoms"].shape == (4,)

    def test_getitem_dtypes(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        frame = ds[0]
        assert frame["coord"].dtype == np.float64
        assert frame["atype"].dtype == np.int64

    def test_getitem_out_of_range(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        with pytest.raises(IndexError):
            ds[999]

    def test_natoms_vec(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        natoms = ds[0]["natoms"]
        assert natoms[0] == 6
        assert natoms[2] == 3  # O count
        assert natoms[3] == 3  # H count

    def test_auto_batch_size(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size="auto")
        assert ds.batch_size == 6

    def test_auto_batch_size_with_rule(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size="auto:12")
        assert ds.batch_size == 2

    def test_int_batch_size(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=3)
        assert ds.batch_size == 3

    def test_mixed_type(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert ds.mixed_type is True


# ============================================================
# Trainer compatibility interface
# ============================================================


class TestTrainerInterface:
    """Test Trainer compatibility interface."""

    def test_systems(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert len(ds.systems) == 1
        assert ds.systems[0] is ds

    def test_dataloaders(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert len(ds.dataloaders) == 1

    def test_index(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert ds.index == [5]

    def test_total_batch(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert ds.total_batch == 5

    def test_batch_sizes(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert ds.batch_sizes == [2]

    def test_sampler_list(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        assert len(ds.sampler_list) == 1

    def test_add_data_requirement(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        req = [DataRequirementItem("virial", 9, atomic=False, must=False, default=0.0)]
        ds.add_data_requirement(req)
        frame = ds[0]
        assert frame["find_virial"] == 0.0
        assert frame["virial"].shape == (9,)

    def test_add_data_requirement_existing_key(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        req = [DataRequirementItem("energy", 1, atomic=False, must=True)]
        ds.add_data_requirement(req)
        assert ds[0]["find_energy"] == 1.0

    def test_preload_noop(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        ds.preload_and_modify_all_data_torch()

    def test_set_noise_deprecated_noop(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        for obj in (ds, ds._reader):
            with pytest.warns(DeprecationWarning, match="set_noise"):
                assert obj.set_noise({}) is None


# ============================================================
# DataLoader iteration
# ============================================================


class TestDataLoaderIteration:
    """Test DataLoader iteration with LmdbDataset."""

    def test_batch_iteration(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        from torch.utils.data import (
            DataLoader,
        )

        with torch.device("cpu"):
            dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=ds._collate)
            batch = next(iter(dl))
        assert batch["coord"].shape == (2, 6, 3)
        assert batch["energy"].shape == (2, 1)
        assert batch["atype"].shape == (2, 6)
        assert isinstance(batch["fid"], list)
        assert batch["sid"] == 0

    def test_inner_dataloader(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        with torch.device("cpu"):
            batch = next(iter(ds.dataloaders[0]))
        assert batch["coord"].shape[0] == 2

    def test_dataset_seed_matches_shared_sampler(self, lmdb_dir):
        """The dataset's public seed controls the same pass as the shared reader."""
        dataset = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2, seed=42)
        reference = LmdbBatchSampler(dataset._reader, shuffle=True, seed=42)
        assert list(dataset._batch_sampler) == list(reference)
        assert list(dataset._batch_sampler) == list(reference)

    def test_parallel_batch_loader_has_finite_epoch(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        sampler = LmdbBatchSampler(ds._reader, shuffle=False)
        loader = LmdbBatchDataLoader(
            ds,
            sampler,
            pin_memory=False,
            num_workers=2,
        )
        try:
            assert sum(batch["coord"].shape[0] for batch in loader) == 10
        finally:
            loader.close()

    def test_parallel_loaders_share_pool_for_same_dataset(self, lmdb_dir):
        first_data = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        second_data = LmdbDataset(
            f"{lmdb_dir}/.",
            type_map=["O", "H"],
            batch_size=2,
        )
        first = LmdbBatchDataLoader(
            first_data,
            LmdbBatchSampler(first_data._reader, shuffle=True, seed=1),
            pin_memory=False,
            num_workers=2,
        )
        second = LmdbBatchDataLoader(
            second_data,
            LmdbBatchSampler(second_data._reader, shuffle=True, seed=2),
            pin_memory=False,
            num_workers=2,
        )
        first_iterator = iter(first)
        second_iterator = iter(second)
        try:
            next(first_iterator)
            next(second_iterator)
            assert first._batch_iterator._pool is second._batch_iterator._pool
            first.close()
            assert next(second_iterator)["coord"].shape == (2, 6, 3)
        finally:
            first.close()
            second.close()

    def test_small_batch_stays_synchronous(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        loader = LmdbBatchDataLoader(
            ds,
            LmdbBatchSampler(ds._reader, shuffle=False),
            pin_memory=False,
            num_workers=4,
        )
        try:
            assert next(iter(loader))["coord"].shape == (2, 6, 3)
            assert not loader._batch_iterator.started
            assert loader._batch_iterator._pending is None
        finally:
            loader.close()

    def test_partial_successor_is_deferred(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=4)
        loader = LmdbBatchDataLoader(
            ds,
            LmdbBatchSampler(ds._reader, shuffle=False),
            pin_memory=False,
            num_workers=4,
        )
        iterator = iter(loader)
        try:
            assert next(iterator)["coord"].shape[0] == 4
            assert next(iterator)["coord"].shape[0] == 4
            assert loader._batch_iterator._pending is None
            deferred = loader._batch_iterator._deferred_indices
            assert deferred is not None
            assert len(deferred) == 2
            assert next(iterator)["coord"].shape[0] == 2
        finally:
            loader.close()

    def test_requirements_freeze_after_batch_read(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        loader = LmdbBatchDataLoader(
            ds,
            LmdbBatchSampler(ds._reader, shuffle=False),
            pin_memory=False,
            num_workers=0,
        )
        try:
            next(iter(loader))
            with pytest.raises(RuntimeError, match="must be registered before reading"):
                ds.add_data_requirement([DataRequirementItem("late_label", 1)])
        finally:
            loader.close()

    def test_full_epoch(self, lmdb_dir):
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=3)
        from torch.utils.data import (
            DataLoader,
        )

        with torch.device("cpu"):
            dl = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=ds._collate)
            total_frames = sum(batch["coord"].shape[0] for batch in dl)
        assert total_frames == 10

    def test_loss_ignores_phantom_atoms(self, lmdb_dir, monkeypatch):
        """Padding a batch with phantom atoms leaves its loss untouched.

        This closes the loop from the loader to the loss: the slots a
        mixed-nloc batch adds must enter neither the energy term, which
        normalizes by atom count, nor the per-atom force mean.
        """
        monkeypatch.setattr("deepmd.pt.loss.ener.env.DEVICE", torch.device("cpu"))
        ds = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=3)
        ds.add_data_requirement(
            [
                DataRequirementItem("energy", 1, atomic=False, must=False),
                DataRequirementItem("force", 3, atomic=True, must=False),
            ]
        )
        loss_module = EnergyStdLoss(
            starter_learning_rate=1.0,
            start_pref_e=1.0,
            limit_pref_e=1.0,
            start_pref_f=1.0,
            limit_pref_f=1.0,
        )

        def score(batch):
            """Loss of a constant-zero prediction against this batch's labels."""

            def zero_model(**kwargs):
                return {
                    "energy": torch.zeros_like(batch["energy"]),
                    "force": torch.zeros_like(batch["force"]),
                }

            _, loss, _ = loss_module(
                {"atype": batch["atype"]},
                zero_model,
                {
                    "energy": batch["energy"],
                    "find_energy": batch["find_energy"],
                    "force": batch["force"],
                    "find_force": batch["find_force"],
                },
                natoms=int(batch["atype"].shape[-1]),
                learning_rate=1.0,
            )
            return float(loss)

        with torch.device("cpu"):
            batch = ds._collate([ds[index] for index in range(3)])
            nframes, nloc = batch["atype"].shape
            padded = dict(batch)
            padded["atype"] = torch.cat(
                [
                    batch["atype"],
                    torch.full((nframes, 2), PHANTOM_ATOM_TYPE, dtype=torch.int64),
                ],
                dim=1,
            )
            padded["force"] = torch.cat(
                [batch["force"], torch.zeros((nframes, 2, 3), dtype=torch.float64)],
                dim=1,
            )
            assert score(padded) == pytest.approx(score(batch), rel=1e-12)

    def test_partial_labels_form_homogeneous_loss_batches(self, tmp_path, monkeypatch):
        """Default-filled labels must never share a scalar flag with real ones."""
        monkeypatch.setattr("deepmd.pt.loss.ener.env.DEVICE", torch.device("cpu"))
        path = str(tmp_path / "partial.lmdb")
        _create_partially_labeled_lmdb(path)
        ds = LmdbDataset(path, type_map=["O", "H"], batch_size=2)
        ds.add_data_requirement(
            [
                DataRequirementItem("energy", 1, atomic=False, must=False, default=7.0),
                DataRequirementItem("force", 3, atomic=True, must=False, default=11.0),
            ]
        )

        sampler = LmdbBatchSampler(ds._reader, shuffle=True, seed=11)
        batches = list(sampler)
        assert len(sampler) == len(batches) == 2
        # Complementary labels must not share a batch: the frames carrying
        # energy are indices 0 and 2, those carrying force are 1 and 3.
        for indices in batches:
            assert len({index % 2 for index in indices}) == 1

        distributed_batches = []
        for rank in range(2):
            distributed = DistributedLmdbBatchSampler(
                ds._reader,
                rank=rank,
                world_size=2,
                shuffle=True,
                seed=11,
            )
            rank_batches = list(distributed)
            assert len(distributed) == len(rank_batches) == 1
            distributed_batches.extend(rank_batches)
        assert sorted(index for batch in distributed_batches for index in batch) == [
            0,
            1,
            2,
            3,
        ]

        loss_module = EnergyStdLoss(
            starter_learning_rate=1.0,
            start_pref_e=1.0,
            limit_pref_e=1.0,
        )
        force_loss_module = EnergyStdLoss(
            starter_learning_rate=1.0,
            start_pref_f=1.0,
            limit_pref_f=1.0,
        )
        observed_flags = set()
        with torch.device("cpu"):
            batches = list(ds._inner_dataloader)
            stat_batches = [
                batch for dataloader in ds.dataloaders for batch in dataloader
            ]
        assert {
            (float(batch["find_energy"]), float(batch["find_force"]))
            for batch in stat_batches
        } == {(1.0, 0.0), (0.0, 1.0)}
        for batch in batches:
            flags = (float(batch["find_energy"]), float(batch["find_force"]))
            observed_flags.add(flags)

            def zero_model(_batch=batch, **kwargs):
                return {
                    "energy": torch.zeros_like(_batch["energy"]),
                    "force": torch.zeros_like(_batch["force"]),
                }

            _, loss, _ = loss_module(
                {},
                zero_model,
                {
                    "energy": batch["energy"],
                    "find_energy": batch["find_energy"],
                },
                natoms=6,
                learning_rate=1.0,
            )
            if flags[0] == 0.0:
                assert loss.item() == 0.0
            else:
                assert loss.item() > 0.0

            _, force_loss, _ = force_loss_module(
                {},
                zero_model,
                {
                    "force": batch["force"],
                    "find_force": batch["find_force"],
                },
                natoms=6,
                learning_rate=1.0,
            )
            if flags[1] == 0.0:
                assert force_loss.item() == 0.0
            else:
                assert force_loss.item() > 0.0
        assert observed_flags == {(1.0, 0.0), (0.0, 1.0)}

    def test_unrequested_labels_do_not_partition_batches(self, tmp_path):
        """Raw labels outside the active requirements cannot alter sampling."""
        path = str(tmp_path / "partial-virial.lmdb")
        _create_partially_virial_lmdb(path)
        ds = LmdbDataset(path, type_map=["O", "H"], batch_size=2)
        ds.add_data_requirement(
            [DataRequirementItem("energy", 1, atomic=False, must=False)]
        )

        groups = ds._reader.availability_groups(np.arange(len(ds), dtype=np.int64))
        assert len(groups) == 1
        np.testing.assert_array_equal(groups[0], np.arange(len(ds)))

    def test_default_backed_fparam_survives_statistics(self, lmdb_dir):
        """Statistics retain explicit and default-resolved frame parameters."""
        environment = lmdb.open(lmdb_dir, readonly=False, lock=False)
        with environment.begin(write=True) as transaction:
            for index in range(0, 10, 2):
                key = format(index, "012d").encode()
                frame = msgpack.unpackb(transaction.get(key), raw=False)
                frame["fparam"] = {
                    "type": "<f8",
                    "shape": (2,),
                    "data": np.array([2.0, 3.0], dtype=np.float64).tobytes(),
                }
                transaction.put(key, msgpack.packb(frame, use_bin_type=True))
        environment.close()

        dataset = LmdbDataset(lmdb_dir, type_map=["O", "H"], batch_size=2)
        dataset.add_data_requirement(
            [
                DataRequirementItem(
                    "fparam",
                    2,
                    atomic=False,
                    default=np.array([0.0, 1.0]),
                    source_policy="default",
                )
            ]
        )
        sampled = make_stat_input(
            dataset.systems,
            dataset.dataloaders,
            nbatches=5,
        )
        fparam = sampled[0]["fparam"]
        explicit = torch.tensor(
            [2.0, 3.0],
            dtype=fparam.dtype,
            device=fparam.device,
        )
        default = torch.tensor(
            [0.0, 1.0],
            dtype=fparam.dtype,
            device=fparam.device,
        )

        assert float(sampled[0]["find_fparam"]) == 1.0
        assert int(torch.all(fparam == explicit, dim=1).sum()) == 5
        assert int(torch.all(fparam == default, dim=1).sum()) == 5


# ============================================================
# Collate function
# ============================================================


_BARE_DECODE_CONFIG = LmdbDecodeConfig(
    ntypes=2, natoms=0, type_remap=None, data_requirements={}
)


def _collate(frames):
    """Collate hand-built frames with no registered data requirements."""
    return _collate_lmdb_batch(frames, _BARE_DECODE_CONFIG)


class TestCollate:
    """Test collate function."""

    def test_collate_basic(self):
        rng = np.random.default_rng(42)
        frames = [
            {
                "coord": rng.standard_normal((4, 3)),
                "energy": np.array([1.0]),
                "find_energy": 1.0,
                "fid": 0,
            },
            {
                "coord": rng.standard_normal((4, 3)),
                "energy": np.array([2.0]),
                "find_energy": 1.0,
                "fid": 1,
            },
        ]
        batch = _collate(frames)
        assert batch["coord"].shape == (2, 4, 3)
        assert batch["fid"] == [0, 1]
        assert batch["sid"] == 0

    def test_collate_skips_type(self):
        frames = [
            {"coord": np.zeros((2, 3)), "type": np.array([0, 1])},
            {"coord": np.zeros((2, 3)), "type": np.array([0, 1])},
        ]
        assert "type" not in _collate(frames)

    def test_collate_none_values(self):
        frames = [
            {"coord": np.zeros((2, 3)), "box": None},
            {"coord": np.zeros((2, 3)), "box": None},
        ]
        assert _collate(frames)["box"] is None

    def test_collate_demotes_mixed_find_flags(self):
        """One scalar flag cannot claim a label only some frames supply."""
        frames = [
            {"coord": np.zeros((2, 3)), "find_energy": 1.0},
            {"coord": np.zeros((2, 3)), "find_energy": 0.0},
        ]
        assert float(_collate(frames)["find_energy"]) == 0.0

    def test_collate_keeps_unanimous_find_flags(self):
        frames = [
            {"coord": np.zeros((2, 3)), "find_energy": 1.0},
            {"coord": np.zeros((2, 3)), "find_energy": 1.0},
        ]
        assert float(_collate(frames)["find_energy"]) == 1.0

    def test_collate_pads_the_atom_axis(self):
        """Frames of different atom counts stack into one padded batch."""
        frames = [
            {
                "coord": np.ones((2, 3)),
                "atype": np.zeros(2, dtype=np.int64),
                "energy": np.array([1.0]),
            },
            {
                "coord": np.ones((4, 3)),
                "atype": np.zeros(4, dtype=np.int64),
                "energy": np.array([2.0]),
            },
        ]
        batch = _collate(frames)
        assert batch["coord"].shape == (2, 4, 3)
        assert batch["atype"].shape == (2, 4)
        # The short frame keeps its two atoms and gains two phantom slots.
        assert batch["atype"][0].tolist() == [
            0,
            0,
            PHANTOM_ATOM_TYPE,
            PHANTOM_ATOM_TYPE,
        ]
        assert batch["atype"][1].tolist() == [0, 0, 0, 0]
        assert torch.all(batch["coord"][0, 2:] == 0)
        # Frame-level fields keep their own shape.
        assert batch["energy"].shape == (2, 1)


# ============================================================
# Type map remapping (PT-specific: LmdbDataset)
# ============================================================


def _create_test_lmdb_with_type_map(
    path: str,
    nframes: int = 10,
    natoms: int = 6,
    lmdb_type_map: list[str] | None = None,
) -> None:
    """Create a minimal LMDB dataset with type_map in metadata."""
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    fmt = "012d"
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": fmt,
        "system_info": {"natoms": [natoms // 2, natoms // 2]},
    }
    if lmdb_type_map is not None:
        metadata["type_map"] = lmdb_type_map
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for i in range(nframes):
            txn.put(
                format(i, fmt).encode(),
                msgpack.packb(_make_frame(natoms=natoms, seed=i), use_bin_type=True),
            )
    env.close()


@pytest.fixture
def lmdb_with_type_map(tmp_path):
    lmdb_path = str(tmp_path / "typed.lmdb")
    _create_test_lmdb_with_type_map(
        lmdb_path, nframes=10, natoms=6, lmdb_type_map=["O", "H"]
    )
    return lmdb_path


class TestTypeMapRemappingDataset:
    """Test type_map remapping in LmdbDataset (PT-specific)."""

    def test_dataset_remap_reversed(self, lmdb_with_type_map):
        ds = LmdbDataset(lmdb_with_type_map, type_map=["H", "O"], batch_size=2)
        frame = ds[0]
        np.testing.assert_array_equal(frame["atype"][:3], [1, 1, 1])
        np.testing.assert_array_equal(frame["atype"][3:], [0, 0, 0])

    def test_dataset_remap_batch(self, lmdb_with_type_map):
        ds = LmdbDataset(lmdb_with_type_map, type_map=["H", "O"], batch_size=2)
        with torch.device("cpu"):
            batch = next(iter(ds.dataloaders[0]))
        for i in range(batch["atype"].shape[0]):
            np.testing.assert_array_equal(batch["atype"][i, :3].numpy(), [1, 1, 1])
            np.testing.assert_array_equal(batch["atype"][i, 3:].numpy(), [0, 0, 0])

    def test_dataset_no_remap_when_match(self, lmdb_with_type_map):
        ds = LmdbDataset(lmdb_with_type_map, type_map=["O", "H"], batch_size=2)
        np.testing.assert_array_equal(ds[0]["atype"][:3], [0, 0, 0])


# ============================================================
# Distributed sampler
# ============================================================


def _create_multi_nloc_lmdb(path: str) -> None:
    """Create an LMDB with frames of varying nloc for distributed tests."""
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    fmt = "012d"
    nframes = 30
    frame_nlocs = []
    with env.begin(write=True) as txn:
        idx = 0
        for natoms in [4, 6, 8]:
            for i in range(10):
                txn.put(
                    format(idx, fmt).encode(),
                    msgpack.packb(
                        _make_frame(natoms=natoms, seed=idx * 100), use_bin_type=True
                    ),
                )
                frame_nlocs.append(natoms)
                idx += 1
        txn.put(
            b"__metadata__",
            msgpack.packb(
                {"nframes": nframes, "frame_idx_fmt": fmt, "frame_nlocs": frame_nlocs},
                use_bin_type=True,
            ),
        )
    env.close()


@pytest.fixture
def multi_nloc_lmdb(tmp_path):
    lmdb_path = str(tmp_path / "multi_nloc.lmdb")
    _create_multi_nloc_lmdb(lmdb_path)
    return lmdb_path


class TestDistributedLmdbBatchSampler:
    """Test DistributedLmdbBatchSampler (pure logic, no torch.distributed)."""

    def test_disjoint_batches(self, multi_nloc_lmdb):
        reader = LmdbDataReader(multi_nloc_lmdb, type_map=["O", "H"], batch_size=1)
        s0 = DistributedLmdbBatchSampler(
            reader, rank=0, world_size=2, shuffle=True, seed=42
        )
        s1 = DistributedLmdbBatchSampler(
            reader, rank=1, world_size=2, shuffle=True, seed=42
        )
        frames0 = {i for batch in s0 for i in batch}
        frames1 = {i for batch in s1 for i in batch}
        assert frames0 & frames1 == set()

    def test_covers_all_frames(self, multi_nloc_lmdb):
        reader = LmdbDataReader(multi_nloc_lmdb, type_map=["O", "H"], batch_size=2)
        s0 = DistributedLmdbBatchSampler(
            reader, rank=0, world_size=2, shuffle=True, seed=42
        )
        s1 = DistributedLmdbBatchSampler(
            reader, rank=1, world_size=2, shuffle=True, seed=42
        )
        all_frames = {i for batch in s0 for i in batch} | {
            i for batch in s1 for i in batch
        }
        assert all_frames == set(range(30))

    def test_len(self, multi_nloc_lmdb):
        import math

        reader = LmdbDataReader(multi_nloc_lmdb, type_map=["O", "H"], batch_size=2)
        total = len(LmdbBatchSampler(reader, shuffle=False))
        samplers = [
            DistributedLmdbBatchSampler(
                reader, rank=rank, world_size=4, shuffle=False, seed=0
            )
            for rank in range(4)
        ]
        assert {len(sampler) for sampler in samplers} == {math.ceil(total / 4)}
        assert all(len(list(sampler)) == len(sampler) for sampler in samplers)

    def test_deterministic(self, multi_nloc_lmdb):
        reader = LmdbDataReader(multi_nloc_lmdb, type_map=["O", "H"], batch_size=2)
        s1 = DistributedLmdbBatchSampler(
            reader, rank=0, world_size=2, shuffle=True, seed=42
        )
        s2 = DistributedLmdbBatchSampler(
            reader, rank=0, world_size=2, shuffle=True, seed=42
        )
        assert list(s1) == list(s2)

    def test_set_epoch_changes_order(self, multi_nloc_lmdb):
        reader = LmdbDataReader(multi_nloc_lmdb, type_map=["O", "H"], batch_size=2)
        s = DistributedLmdbBatchSampler(
            reader, rank=0, world_size=2, shuffle=True, seed=42
        )
        s.set_epoch(0)
        e0 = list(s)
        s.set_epoch(1)
        e1 = list(s)
        assert e0 != e1

    def test_single_gpu_fallback(self, multi_nloc_lmdb):
        reader = LmdbDataReader(multi_nloc_lmdb, type_map=["O", "H"], batch_size=2)
        single = {
            i
            for batch in LmdbBatchSampler(reader, shuffle=True, seed=42)
            for i in batch
        }
        dist = {
            i
            for batch in DistributedLmdbBatchSampler(
                reader, rank=0, world_size=1, shuffle=True, seed=42
            )
            for i in batch
        }
        assert single == dist == set(range(30))

    def test_same_nloc_per_batch(self, multi_nloc_lmdb):
        reader = LmdbDataReader(multi_nloc_lmdb, type_map=["O", "H"], batch_size=2)
        s = DistributedLmdbBatchSampler(
            reader, rank=0, world_size=2, shuffle=True, seed=42
        )
        for batch in s:
            nlocs = {reader.frame_nlocs[idx] for idx in batch}
            assert len(nlocs) == 1


# ============================================================
# auto_prob / merge_lmdb (PT-specific: LmdbDataset integration)
# ============================================================


def _create_lmdb_with_system_ids(
    path: str,
    system_frames: list[int],
    natoms: int = 6,
    type_map: list[str] | None = None,
) -> str:
    total = sum(system_frames)
    frame_system_ids = []
    for sid, nf in enumerate(system_frames):
        frame_system_ids.extend([sid] * nf)
    env = lmdb.open(path, map_size=50 * 1024 * 1024)
    fmt = "012d"
    with env.begin(write=True) as txn:
        meta = {
            "nframes": total,
            "frame_idx_fmt": fmt,
            "system_info": {"natoms": [natoms // 2, natoms // 2]},
            "frame_system_ids": frame_system_ids,
            "frame_nlocs": [natoms] * total,
        }
        if type_map is not None:
            meta["type_map"] = type_map
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
        for i in range(total):
            txn.put(
                format(i, fmt).encode(),
                msgpack.packb(
                    _make_frame(natoms=natoms, seed=i % 100), use_bin_type=True
                ),
            )
    env.close()
    return path


@pytest.fixture
def auto_prob_lmdb(tmp_path):
    path = str(tmp_path / "auto_prob.lmdb")
    _create_lmdb_with_system_ids(
        path, system_frames=[50, 100, 150], natoms=6, type_map=["O", "H"]
    )
    return path


class TestAutoProbDataset:
    """Test LmdbDataset with auto_prob_style."""

    @pytest.mark.parametrize(
        ("auto_prob", "expected_frames"),
        [("prob_uniform", 300), ("prob_sys_size;0:1:0.5;1:2:0.5", 350)],
    )
    def test_summary_reports_exact_pass_frames(
        self,
        auto_prob_lmdb: str,
        caplog: pytest.LogCaptureFixture,
        auto_prob: str,
        expected_frames: int,
    ) -> None:
        ds = LmdbDataset(
            auto_prob_lmdb,
            type_map=["O", "H"],
            batch_size=4,
            auto_prob_style=auto_prob,
        )
        try:
            with caplog.at_level("INFO", logger="deepmd.pt.utils.lmdb_dataset"):
                ds.print_summary("training", None)
            assert f"300->{expected_frames} frames" in caplog.text
            assert sum(len(batch) for batch in ds._batch_sampler) == expected_frames
        finally:
            ds.close()

    def test_dataset_auto_prob_passthrough(self, auto_prob_lmdb):
        ds = LmdbDataset(
            auto_prob_lmdb,
            type_map=["O", "H"],
            batch_size=4,
            auto_prob_style="prob_sys_size;0:1:0.5;1:3:0.5",
        )
        assert ds._block_targets is not None

    def test_dataset_auto_prob_none(self, auto_prob_lmdb):
        ds = LmdbDataset(auto_prob_lmdb, type_map=["O", "H"], batch_size=4)
        assert ds._block_targets is None

    def test_dataset_auto_prob_no_system_ids(self, lmdb_dir):
        ds = LmdbDataset(
            lmdb_dir,
            type_map=["O", "H"],
            batch_size=4,
            auto_prob_style="prob_sys_size;0:1:1.0",
        )
        assert ds._block_targets is None

    def test_dataset_auto_prob_iteration(self, auto_prob_lmdb):
        ds = LmdbDataset(
            auto_prob_lmdb,
            type_map=["O", "H"],
            batch_size=4,
            auto_prob_style="prob_sys_size;0:1:0.5;1:3:0.5",
        )
        count = sum(len(batch) for batch in ds._batch_sampler)
        assert count > 300  # expanded

    def test_total_batch_matches_auto_prob_sampler(self, auto_prob_lmdb):
        ds = LmdbDataset(
            auto_prob_lmdb,
            type_map=["O", "H"],
            batch_size=4,
            auto_prob_style="prob_sys_size;0:1:0.5;1:3:0.5",
        )
        assert ds.total_batch == len(ds._batch_sampler)
        assert ds.index == [ds.total_batch]
        assert ds.index != ds._reader.index

    def test_distributed_len_includes_auto_prob_expansion(self, auto_prob_lmdb):
        import math

        ds = LmdbDataset(
            auto_prob_lmdb,
            type_map=["O", "H"],
            batch_size=4,
            auto_prob_style="prob_sys_size;0:1:0.5;1:3:0.5",
        )
        global_batches = len(ds._batch_sampler)
        dist_sampler_rank0 = DistributedLmdbBatchSampler(
            ds._reader,
            rank=0,
            world_size=2,
            shuffle=False,
            block_targets=ds._block_targets,
        )
        dist_sampler_rank1 = DistributedLmdbBatchSampler(
            ds._reader,
            rank=1,
            world_size=2,
            shuffle=False,
            block_targets=ds._block_targets,
        )
        assert len(dist_sampler_rank0) == math.ceil(global_batches / 2)
        assert len(dist_sampler_rank1) == math.ceil(global_batches / 2)
        assert len(dist_sampler_rank0) == len(list(dist_sampler_rank0))
        assert len(dist_sampler_rank1) == len(list(dist_sampler_rank1))

    def test_distributed_builds_batches_once_per_epoch(
        self, auto_prob_lmdb, monkeypatch
    ):
        """Batch construction is shared by ``__len__`` and ``__iter__``."""
        builds = 0
        real_build = lmdb_data._build_all_batches

        def counting_build(*args, **kwargs):
            nonlocal builds
            builds += 1
            return real_build(*args, **kwargs)

        monkeypatch.setattr(lmdb_data, "_build_all_batches", counting_build)
        ds = LmdbDataset(
            auto_prob_lmdb,
            type_map=["O", "H"],
            batch_size=4,
            auto_prob_style="prob_sys_size;0:1:0.5;1:3:0.5",
        )
        dist_sampler = DistributedLmdbBatchSampler(
            ds._reader,
            rank=1,
            world_size=2,
            shuffle=False,
            block_targets=ds._block_targets,
        )

        assert builds == 0
        expected_len = (len(ds._batch_sampler) + 1) // 2
        builds = 0
        assert len(dist_sampler) == expected_len
        assert len(list(dist_sampler)) == expected_len
        assert builds == 1

        # A new epoch reshuffles, and so must rebuild exactly once more.
        dist_sampler.set_epoch(1)
        assert len(list(dist_sampler)) == len(dist_sampler)
        assert builds == 2


class TestMergeLmdbSystemIds:
    """Test merge_lmdb propagates frame_system_ids."""

    def test_merge_does_not_close_active_source_reader(self, tmp_path):
        src1, src2 = str(tmp_path / "live1.lmdb"), str(tmp_path / "live2.lmdb")
        _create_test_lmdb(src1, nframes=3, natoms=6)
        _create_test_lmdb(src2, nframes=2, natoms=6)
        active = LmdbDataReader(src1, ["O", "H"])
        try:
            merge_lmdb([src1, src2], str(tmp_path / "live_merged.lmdb"))
            assert active[0]["coord"].shape == (6, 3)
        finally:
            active.close()

    def test_failed_merge_releases_source_lease(self, tmp_path):
        src = str(tmp_path / "overflow_source.lmdb")
        _create_test_lmdb(src, nframes=3, natoms=6)
        active = LmdbDataReader(src, ["O", "H"])
        resolved = active.lmdb_path
        initial_refcount = _ENV_CACHE[resolved][1]
        try:
            with pytest.raises(lmdb.MapFullError):
                merge_lmdb(
                    [src],
                    str(tmp_path / "overflow_destination.lmdb"),
                    map_size=4096,
                )
            assert _ENV_CACHE[resolved][1] == initial_refcount
        finally:
            active.close()
        assert resolved not in _ENV_CACHE

    def test_merge_propagates_system_ids(self, tmp_path):
        src1, src2 = str(tmp_path / "src1.lmdb"), str(tmp_path / "src2.lmdb")
        _create_lmdb_with_system_ids(
            src1, system_frames=[5, 10], natoms=6, type_map=["O", "H"]
        )
        _create_lmdb_with_system_ids(
            src2, system_frames=[3, 7], natoms=6, type_map=["O", "H"]
        )
        dst = str(tmp_path / "merged.lmdb")
        merge_lmdb([src1, src2], dst)
        reader = LmdbDataReader(dst, ["O", "H"])
        assert reader.nframes == 25
        assert reader.nsystems == 4
        sids = list(reader.frame_system_ids)
        assert sids[:5] == [0] * 5
        assert sids[5:15] == [1] * 10
        assert sids[15:18] == [2] * 3
        assert sids[18:25] == [3] * 7

    @pytest.mark.parametrize("relation", ["same", "ancestor", "descendant", "symlink"])
    def test_merge_rejects_overlapping_paths(self, tmp_path, relation):
        src = tmp_path / "input.lmdb"
        _create_test_lmdb(str(src), nframes=3, natoms=6)
        alias = tmp_path / "alias"
        alias.symlink_to(src, target_is_directory=True)
        dst = {
            "same": src,
            "ancestor": tmp_path,
            "descendant": src / "out",
            "symlink": alias,
        }[relation]
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(src)], str(dst))
        assert LmdbDataReader(str(src), ["O", "H"]).nframes == 3

    @pytest.mark.parametrize("chained", [False, True])
    def test_merge_preserves_source_alias_inside_destination(self, tmp_path, chained):
        src = tmp_path / "input.lmdb"
        _create_test_lmdb(str(src), nframes=3, natoms=6)
        dst = tmp_path / "output.lmdb"
        dst.mkdir()
        sentinel = dst / "sentinel"
        sentinel.write_text("original")
        alias = dst / "source-link"
        alias.symlink_to(src, target_is_directory=True)
        source = alias
        if chained:
            source = tmp_path / "outer-link"
            source.symlink_to(alias.relative_to(tmp_path), target_is_directory=True)
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(source)], str(dst))
        assert alias.is_symlink()
        assert sentinel.read_text() == "original"
        assert LmdbDataReader(str(source), ["O", "H"]).nframes == 3

    @pytest.mark.skipif(os.name != "posix", reason="POSIX double-slash paths")
    @pytest.mark.parametrize("kind", ["descendant", "link", "chain"])
    def test_merge_preserves_double_slash_source(self, tmp_path, kind):
        dst = tmp_path / "output"
        dst.mkdir()
        (dst / "sentinel").touch()
        src = (dst if kind == "descendant" else tmp_path) / "input"
        _create_test_lmdb(str(src), nframes=3, natoms=6)
        source = "/" + str(src)
        if kind != "descendant":
            alias = dst / "link"
            alias.symlink_to(src)
            source = "/" + str(alias)
            if kind == "chain":
                outer = tmp_path / "outer"
                outer.symlink_to(source)
                source = str(outer)
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([source], str(dst))
        assert (dst / "sentinel").is_file()
        assert LmdbDataReader(source, ["O", "H"]).nframes == 3

    @pytest.mark.skipif(os.name != "nt", reason="Windows directory junctions")
    def test_merge_preserves_junction_chain(self, tmp_path):
        import subprocess

        dst = tmp_path / "output"
        dst.mkdir()
        sentinel = dst / "sentinel"
        sentinel.touch()
        src = tmp_path / "input"
        _create_test_lmdb(str(src), nframes=3, natoms=6)
        outer = tmp_path / "outer"
        for link, target in [(dst / "inner", src), (outer, dst / "inner")]:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True
            )
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(outer)], str(dst))
        assert sentinel.is_file()
        assert LmdbDataReader(str(outer), ["O", "H"]).nframes == 3

    def test_merge_old_lmdb_no_system_ids(self, tmp_path):
        src1, src2 = str(tmp_path / "old1.lmdb"), str(tmp_path / "old2.lmdb")
        _create_test_lmdb(src1, nframes=5, natoms=6)
        _create_test_lmdb(src2, nframes=3, natoms=6)
        dst = str(tmp_path / "merged_old.lmdb")
        merge_lmdb([src1, src2], dst)
        reader = LmdbDataReader(dst, ["O", "H"])
        assert reader.nsystems == 2
        assert list(reader.frame_system_ids[:5]) == [0] * 5
        assert list(reader.frame_system_ids[5:8]) == [1] * 3

    def test_empty_sources_preserve_destination(self, tmp_path):
        dst = tmp_path / "output"
        _create_test_lmdb(str(dst))
        with pytest.raises(ValueError, match="source LMDB"):
            merge_lmdb([], str(dst))
        assert (dst / "data.mdb").is_file()

    @pytest.mark.parametrize("existing", [False, True])
    def test_unrelated_directory_is_preserved(self, tmp_path, lmdb_dir, existing):
        dst = tmp_path / "output"
        if existing:
            _create_test_lmdb(str(dst))
        else:
            dst.mkdir()
        marker = dst / "notes"
        marker.write_text("keep")
        with pytest.raises(ValueError, match="non-LMDB"):
            merge_lmdb([str(lmdb_dir)], str(dst))
        assert marker.read_text() == "keep"

    @pytest.mark.parametrize("count", ["not-a-count", -1, True, 0, 1])
    def test_malformed_destination_is_preserved(self, tmp_path, lmdb_dir, count):
        dst = str(tmp_path / "output")
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.put(b"__metadata__", msgpack.packb({"nframes": count}))
            txn.put(b"notes", b"keep")
        with pytest.raises(ValueError, match="LMDB"):
            merge_lmdb([str(lmdb_dir)], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"notes") == b"keep"

    def test_unrelated_key_cannot_replace_a_frame(self, tmp_path, lmdb_dir):
        dst = str(tmp_path / "output")
        _create_test_lmdb(dst, nframes=2)
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.delete(b"000000000001")
            txn.put(b"notes", b"keep")
        with pytest.raises(ValueError, match="LMDB contents"):
            merge_lmdb([str(lmdb_dir)], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"notes") == b"keep"

    def test_non_frame_before_valid_frame_is_preserved(self, tmp_path, lmdb_dir):
        dst = str(tmp_path / "output")
        _create_test_lmdb(dst, nframes=2)
        payload = msgpack.packb({"notes": "keep"})
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.put(b"000000000000", payload)
        with pytest.raises(ValueError, match="Invalid LMDB frame"):
            merge_lmdb([str(lmdb_dir)], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"000000000000") == payload

    def test_active_destination_is_preserved(self, tmp_path, lmdb_dir):
        dst = str(tmp_path / "output")
        _create_test_lmdb(dst, nframes=2)
        reader = LmdbDataReader(dst, ["O", "H"])
        try:
            with pytest.raises(ValueError, match="open LMDB"):
                merge_lmdb([str(lmdb_dir)], dst)
        finally:
            reader.close()
        assert lmdb_data._read_metadata_of(dst)["nframes"] == 2

    def test_replace_existing_dataset(self, tmp_path):
        dst = str(tmp_path / "output")
        src = str(tmp_path / "input")
        _create_test_lmdb(dst, nframes=1)
        _create_test_lmdb(src, nframes=2)
        merge_lmdb([src], dst)
        assert lmdb_data._read_metadata_of(dst)["nframes"] == 2

    def test_merge_preserves_type_map(self, tmp_path):
        src1, src2 = str(tmp_path / "tm1.lmdb"), str(tmp_path / "tm2.lmdb")
        _create_lmdb_with_system_ids(
            src1, system_frames=[5], natoms=6, type_map=["O", "H"]
        )
        _create_lmdb_with_system_ids(
            src2, system_frames=[5], natoms=6, type_map=["O", "H"]
        )
        dst = str(tmp_path / "merged_tm.lmdb")
        merge_lmdb([src1, src2], dst)
        env = lmdb.open(dst, readonly=True, lock=False)
        with env.begin() as txn:
            meta = _read_metadata(txn)
        env.close()
        assert meta.get("type_map") == ["O", "H"]

        reader = LmdbDataReader(dst, ["O", "H"])
        expected_atype = np.array([0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(reader[0]["atype"], expected_atype)
        np.testing.assert_array_equal(reader[5]["atype"], expected_atype)

    @pytest.mark.parametrize(
        "second_type_map",
        [["H", "O"], ["O", "H", "N"]],
        ids=["reordered", "prefix-compatible-superset"],
    )
    def test_merge_rejects_incompatible_type_maps_before_creating_output(
        self, tmp_path, second_type_map
    ):
        """Raw frames cannot be shared under two different type index maps."""
        src1, src2 = str(tmp_path / "tm1.lmdb"), str(tmp_path / "tm2.lmdb")
        _create_lmdb_with_system_ids(
            src1, system_frames=[1], natoms=6, type_map=["O", "H"]
        )
        # Even a prefix-compatible superset is rejected: merge_lmdb deliberately
        # requires identical metadata instead of proving frame-by-frame safety.
        _create_lmdb_with_system_ids(
            src2, system_frames=[1], natoms=6, type_map=second_type_map
        )
        dst = tmp_path / "incompatible.lmdb"
        dst.mkdir()
        marker = dst / "existing-data"
        marker.write_text("preserve me")

        with pytest.raises(ValueError, match="incompatible type_map values") as exc:
            merge_lmdb([src1, src2], str(dst))

        assert src1 in str(exc.value)
        assert src2 in str(exc.value)
        assert marker.read_text() == "preserve me"

    def test_merge_rejects_mixed_explicit_and_missing_type_maps(self, tmp_path):
        """A legacy source without a map cannot be proven index-compatible."""
        src_without_map = str(tmp_path / "legacy.lmdb")
        src_with_map = str(tmp_path / "typed.lmdb")
        _create_test_lmdb(src_without_map, nframes=1, natoms=6)
        _create_lmdb_with_system_ids(
            src_with_map, system_frames=[1], natoms=6, type_map=["O", "H"]
        )
        dst = tmp_path / "mixed_metadata.lmdb"

        with pytest.raises(ValueError, match="mixed type_map metadata") as exc:
            merge_lmdb([src_without_map, src_with_map], str(dst))

        assert "missing" in str(exc.value)
        assert not dst.exists()

    def test_merge_keeps_cached_source_readers_open(self, tmp_path):
        """A merge must release its cache reference without closing readers."""
        src = str(tmp_path / "shared_src.lmdb")
        dst = str(tmp_path / "shared_dst.lmdb")
        _create_lmdb_with_system_ids(
            src, system_frames=[3], natoms=6, type_map=["O", "H"]
        )
        cache_key = str(tmp_path.joinpath("shared_src.lmdb").resolve())
        existing_reader = LmdbDataReader(src, ["O", "H"])
        new_reader = None
        expected_coord = existing_reader[0]["coord"].copy()
        cached_env, refcount_before_merge = lmdb_data._ENV_CACHE[cache_key]

        try:
            merge_lmdb([src], dst)

            # merge_lmdb shares the process-level environment cache with readers.
            # Its temporary reference must be balanced without replacing or
            # invalidating the environment retained by the existing reader.
            env_after_merge, refcount_after_merge = lmdb_data._ENV_CACHE[cache_key]
            assert env_after_merge is cached_env
            assert refcount_after_merge == refcount_before_merge
            np.testing.assert_array_equal(existing_reader[0]["coord"], expected_coord)

            new_reader = LmdbDataReader(src, ["O", "H"])
            env_after_new_reader, refcount_after_new_reader = lmdb_data._ENV_CACHE[
                cache_key
            ]
            assert env_after_new_reader is cached_env
            assert refcount_after_new_reader == refcount_before_merge + 1
            np.testing.assert_array_equal(new_reader[0]["coord"], expected_coord)
        finally:
            # Drop both strong references so their finalizers release the
            # cache entries before the cleanup assertion below.
            del existing_reader, new_reader
            gc.collect()
            # Keep a failing regression isolated from later LMDB tests. On the
            # fixed path reader finalizers normally remove this entry already.
            while cache_key in lmdb_data._ENV_CACHE:
                lmdb_data._close_lmdb(src)


# ============================================================
# Multitask LMDB training
# ============================================================


def test_trainer_releases_lmdb_loader_after_failure() -> None:
    """The PT trainer closes asynchronous loaders on exceptional exit."""
    from deepmd.pt.train.training import (
        Trainer,
    )

    class Loader:
        closed = False

        def close(self) -> None:
            self.closed = True

    loader = Loader()
    trainer = object.__new__(Trainer)
    trainer.training_dataloader = loader
    trainer.validation_dataloader = None

    def fail() -> None:
        raise RuntimeError("training failure")

    trainer._run = fail
    with pytest.raises(RuntimeError, match="training failure"):
        trainer.run()
    assert loader.closed


def test_numb_epoch_counts_mixed_nloc_batches(multi_nloc_lmdb, tmp_path, monkeypatch):
    """One epoch of a ``mix:N`` dataset is one pass over its padded batches.

    The batch count of a mixed-nloc pass depends on how the shuffle groups
    atom counts, so an epoch can only be measured on the sampler the trainer
    will actually iterate -- not on a nominal batch size.
    """
    from deepmd.pt.entrypoints.main import (
        get_trainer,
    )
    from deepmd.utils.argcheck import (
        normalize,
    )
    from deepmd.utils.compat import (
        update_deepmd_input,
    )

    config = {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [4, 4],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "precision": "float64",
                "seed": 1,
            },
            "fitting_net": {"neuron": [8, 8], "precision": "float64", "seed": 1},
            "data_stat_nbatch": 1,
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 50,
            "start_lr": 1e-3,
            "stop_lr": 1e-8,
        },
        "loss": {"type": "ener", "start_pref_e": 1.0, "start_pref_f": 1.0},
        "training": {
            "training_data": {
                "systems": multi_nloc_lmdb,
                "batch_size": "mix:24",
            },
            "numb_epoch": 3,
            "seed": 10,
            "disp_file": str(tmp_path / "lcurve.out"),
            "disp_freq": 100,
            "save_freq": 100,
        },
    }
    monkeypatch.chdir(tmp_path)
    config = normalize(update_deepmd_input(config, warning=False))
    trainer = get_trainer(config)
    try:
        batches_per_epoch = len(trainer.training_dataloader)
        assert trainer.training_dataloader.dataset.mixed_nloc
        assert batches_per_epoch > 0
        assert trainer.num_steps == 3 * batches_per_epoch
    finally:
        trainer.training_dataloader.close()


@pytest.fixture
def multitask_lmdb_setup(tmp_path):
    """Create two LMDB datasets and a multitask training config."""
    for name in ("task1_train", "task2_train", "task1_val", "task2_val"):
        nf = 20 if "train" in name else 10
        _create_test_lmdb_with_type_map(
            str(tmp_path / f"{name}.lmdb"),
            nframes=nf,
            natoms=6,
            lmdb_type_map=["O", "H"],
        )

    config = {
        "model": {
            "shared_dict": {
                "type_map_all": ["O", "H"],
                "my_descriptor": {
                    "type": "se_e2_a",
                    "sel": [4, 4],
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "neuron": [4, 8],
                    "axis_neuron": 4,
                    "precision": "float64",
                },
                "my_fitting": {"neuron": [8, 8], "precision": "float64", "seed": 1},
            },
            "model_dict": {
                "model_1": {
                    "type_map": "type_map_all",
                    "descriptor": "my_descriptor",
                    "fitting_net": "my_fitting",
                    "data_stat_nbatch": 1,
                },
                "model_2": {
                    "type_map": "type_map_all",
                    "descriptor": "my_descriptor",
                    "fitting_net": "my_fitting",
                    "data_stat_nbatch": 1,
                },
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 50,
            "start_lr": 1e-3,
            "stop_lr": 1e-8,
        },
        "loss_dict": {
            "model_1": {
                "type": "ener",
                "start_pref_e": 0.2,
                "limit_pref_e": 1,
                "start_pref_f": 100,
                "limit_pref_f": 1,
                "start_pref_v": 0.0,
                "limit_pref_v": 0.0,
            },
            "model_2": {
                "type": "ener",
                "start_pref_e": 0.2,
                "limit_pref_e": 1,
                "start_pref_f": 100,
                "limit_pref_f": 1,
                "start_pref_v": 0.0,
                "limit_pref_v": 0.0,
            },
        },
        "training": {
            "model_prob": {"model_1": 0.5, "model_2": 0.5},
            "data_dict": {
                "model_1": {
                    "stat_file": str(tmp_path / "stat_model_1.hdf5"),
                    "training_data": {
                        "systems": str(tmp_path / "task1_train.lmdb"),
                        "batch_size": 4,
                    },
                    "validation_data": {
                        "systems": str(tmp_path / "task1_val.lmdb"),
                        "batch_size": 2,
                    },
                },
                "model_2": {
                    "stat_file": str(tmp_path / "stat_model_2.hdf5"),
                    "training_data": {
                        "systems": str(tmp_path / "task2_train.lmdb"),
                        "batch_size": 4,
                    },
                    "validation_data": {
                        "systems": str(tmp_path / "task2_val.lmdb"),
                        "batch_size": 2,
                    },
                },
            },
            "numb_steps": 5,
            "seed": 10,
            "disp_file": str(tmp_path / "lcurve.out"),
            "disp_freq": 2,
            "save_freq": 5,
        },
    }
    return config, tmp_path


class TestMultitaskLmdbTraining:
    """Test multitask training with LMDB datasets.

    Uses se_e2_a (not se_atten) to keep memory usage low on CI runners (~7 GB).
    All assertions are in a single test to avoid creating multiple trainers.
    """

    @pytest.mark.parametrize("grouped", [False, True])
    def test_multitask_lmdb_end_to_end(
        self,
        multitask_lmdb_setup: tuple[dict[str, Any], Path],
        monkeypatch: pytest.MonkeyPatch,
        grouped: bool,
    ) -> None:
        from copy import (
            deepcopy,
        )

        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )
        from deepmd.pt.utils.multi_task import (
            preprocess_shared_params,
        )
        from deepmd.utils.argcheck import (
            normalize,
        )
        from deepmd.utils.compat import (
            update_deepmd_input,
        )

        config, tmp_path = multitask_lmdb_setup
        if grouped:
            config["training"].pop("model_prob")
            config["training"]["model_prob_policy"] = "epoch_length"
            branches = config["training"]["data_dict"]
            branches["model_1"]["training_data"] = [
                {
                    **branches["model_1"]["training_data"],
                    "prob": 0.6,
                    "min_pair_dist": 0.1,
                },
                {**branches["model_2"]["training_data"], "batch_size": 2, "prob": 0.4},
            ]
            branches["model_1"]["validation_data"]["systems"] = [
                branches["model_1"]["validation_data"]["systems"],
                branches["model_2"]["validation_data"]["systems"],
            ]
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "2")
        config = update_deepmd_input(deepcopy(config), warning=True)
        config["model"], shared_links = preprocess_shared_params(config["model"])
        config = normalize(config, multi_task=True)
        if grouped:
            for backend in ("jax", "pd", "tf", "tf2"):
                with pytest.raises(ValueError, match="model_prob_policy"):
                    normalize(deepcopy(config), multi_task=True, backend=backend)
            for invalid in ("typo", None):
                bad = deepcopy(config)
                bad["training"]["model_prob_policy"] = invalid
                with pytest.raises(Exception, match="model_prob_policy"):
                    normalize(bad, multi_task=True, backend="pt")
            one = deepcopy(config)
            del one["model"]["model_dict"]["model_2"]
            with pytest.raises(ValueError, match="at least two tasks"):
                normalize(one, multi_task=True, backend="pt")
        trainer = get_trainer(config, shared_links=shared_links)
        if grouped:
            np.testing.assert_allclose(trainer.model_prob, [25 / 30, 5 / 30])

        # -- trainer init assertions --
        assert trainer.multi_task
        assert set(trainer.model_keys) == {"model_1", "model_2"}

        # -- shared params assertions --
        state_dict = trainer.wrapper.model.state_dict()
        for key in state_dict:
            if "model_1.atomic_model.descriptor" in key:
                key2 = key.replace("model_1", "model_2")
                assert key2 in state_dict
                torch.testing.assert_close(state_dict[key], state_dict[key2])

        # -- get_data assertions --
        for task_key in ["model_1", "model_2"]:
            input_dict, label_dict, log_dict = trainer.get_data(
                is_train=True, task_key=task_key
            )
            assert "coord" in input_dict
            assert "sid" in log_dict
        native_loaders = [
            source.loader
            for loader in trainer.training_dataloader.values()
            for source in iter_data_sources(loader)
        ]
        for loader in native_loaders:
            next(iter(loader))
        assert len({id(loader._batch_iterator._pool) for loader in native_loaders}) == 1

        # -- training run assertions --
        trainer.run()
        assert len(list(tmp_path.glob("model.ckpt*.pt"))) > 0
        assert all(loader._batch_iterator.closed for loader in native_loaders)
        assert all(loader.dataset._reader.closed for loader in native_loaders)

        # Explicit cleanup to free memory on CI
        import gc

        del trainer
        gc.collect()


def test_multiple_lmdb_loader_uses_native_batch_sizes(
    lmdb_dir: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    parent = tmp_path / "nested"
    parent.mkdir()
    second = parent / "second.lmdb"
    _create_test_lmdb(str(second), nframes=4, natoms=8)
    config = {"systems": [lmdb_dir, str(parent)], "batch_size": 2}
    data = create_dataset(config, ["O", "H"])
    loader = create_dataloader(data, config, seed=0)
    try:
        np.testing.assert_allclose(loader.probabilities, [5 / 7, 2 / 7])
        assert loader.epoch_length == 7
        batches = [batch for _ in range(3) for batch in loader]
        assert {int(batch["sid"]) for batch in batches} == {0, 1}
        assert {batch["coord"].shape[1] for batch in batches} == {6, 8}
    finally:
        loader.close()
    assert all(source._reader.closed for source in iter_data_sources(data))


def test_filter_can_remove_the_numpy_subset_of_a_mixed_group(
    lmdb_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    numpy = str(Path(__file__).parent / "water" / "data" / "single")
    config = {"systems": [numpy, lmdb_dir], "batch_size": "filter:8"}
    pt_data = create_dataset(config, ["O", "H"])
    numpy_data = get_data(
        config,
        0,
        ["O", "H"],
        None,
        lmdb_factory=lambda path, batch_size, auto_prob: LmdbDataSystem(
            path, ["O", "H"], batch_size, auto_prob, num_workers=0
        ),
    )
    try:
        assert isinstance(pt_data, LmdbDataset)
        assert numpy_data.get_batch()["coord"].shape == (1, 6, 3)
    finally:
        pt_data.close()
        numpy_data.close()


def test_group_probability_preserves_single_lmdb_auto_prob(
    auto_prob_lmdb: str, lmdb_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    config = [
        {
            "systems": auto_prob_lmdb,
            "batch_size": 2,
            "auto_prob": "prob_sys_size;0:1:0.5;1:3:0.5",
            "prob": 0.6,
        },
        {"systems": lmdb_dir, "batch_size": 2, "prob": 0.4},
    ]
    data = create_dataset(config, ["O", "H"])
    loader = create_dataloader(data, config, seed=0)
    try:
        assert data.children[0]._block_targets
        np.testing.assert_allclose(loader.probabilities, [0.6, 0.4])
        assert len(data.dataloaders) == 2
    finally:
        loader.close()


def test_distributed_lmdb_groups_separate_mass_from_local_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    paths = [str(tmp_path / f"source_{index}.lmdb") for index in range(2)]
    for path, frames in zip(paths, (1, 3), strict=True):
        _create_test_lmdb(path, nframes=frames)
    config = {"systems": paths, "batch_size": 1}
    for rank in (0, 1):
        data = create_dataset(config, ["O", "H"])
        loader = create_dataloader(data, config, seed=0, rank=rank, world_size=2)
        try:
            np.testing.assert_allclose(loader.probabilities, [0.25, 0.75])
            np.testing.assert_array_equal(loader.batch_counts, [1, 2])
            np.testing.assert_array_equal(loader.sampling_sizes, [1, 3])
            assert loader.epoch_length == 4
        finally:
            loader.close()


@pytest.fixture
def uniform_sources(tmp_path: Path) -> tuple[list[str], list[np.ndarray]]:
    paths = [str(tmp_path / f"source_{index}.lmdb") for index in range(3)]
    _create_test_lmdb(paths[0], nframes=2, natoms=6)
    _create_mixed_sid_nloc_lmdb(paths[1], [(1, 6), (7, 10), (3, 16)])
    _create_test_lmdb(paths[2], nframes=2, natoms=18)
    markers = [np.zeros(2, dtype=int), np.repeat([1, 2, 3], [1, 7, 3]), np.full(2, 4)]
    for path, values in zip(paths, markers, strict=True):
        with lmdb.open(path) as database, database.begin(write=True) as transaction:
            for index, value in enumerate(values):
                key = format(index, "012d").encode()
                frame = msgpack.unpackb(transaction.get(key), raw=False)
                frame["energies"] = {
                    "type": "<f8",
                    "shape": [1],
                    "data": np.asarray([value], dtype=np.float64).tobytes(),
                }
                if index % 2 == 0:
                    frame["virials"] = {
                        "type": "<f8",
                        "shape": [9],
                        "data": np.ones(9, dtype=np.float64).tobytes(),
                    }
                transaction.put(key, msgpack.packb(frame, use_bin_type=True))
    return paths, markers


@pytest.mark.parametrize(
    ("backend", "batch_size", "recursive", "ragged"),
    [
        ("pt", 1, False, False),
        ("pt", "max:24", True, False),
        ("pt", "filter:12", False, False),
        ("pt", "mix:50", True, False),
        ("pt_expt", 1, True, False),
        ("pt_expt", "filter:12", True, False),
        ("pt_expt", "mix:50", False, False),
        ("pt_expt", "mix:50", False, True),
    ],
)
def test_uniform_groups_balance_internal_system_frames(
    uniform_sources: tuple[list[str], list[np.ndarray]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    batch_size: int | str,
    recursive: bool,
    ragged: bool,
) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    paths, _ = uniform_sources
    config = {
        "systems": str(tmp_path) if recursive else paths,
        "batch_size": batch_size,
        "auto_prob": "prob_uniform",
    }
    requirements = [
        DataRequirementItem("energy", 1, atomic=False, must=True, high_prec=True),
        DataRequirementItem("virial", 9, atomic=False, must=False, high_prec=True),
    ]
    if backend == "pt":
        data = create_dataset(config, ["O", "H"])
        data.add_data_requirement(requirements)
        owner = create_dataloader(data, config, seed=31)
        batches = chain.from_iterable(repeat(owner))
    else:
        data = get_data(
            config,
            0,
            ["O", "H"],
            None,
            seed=31,
            lmdb_factory=lambda path, size, auto_prob: LmdbDataSystem(
                path, ["O", "H"], size, auto_prob, seed=31, num_workers=0
            ),
        )
        data.add_data_requirements(requirements)
        data.use_ragged_batches(ragged)
        owner = data
        batches = (data.get_batch() for _ in repeat(None))
    counts = np.zeros(5, dtype=np.int64)
    mixed = False
    try:
        for batch in islice(batches, 2500):
            labels = np.asarray(batch["energy"]).reshape(-1).astype(int)
            available = np.asarray(batch["fid"]).reshape(-1).astype(int) % 2 == 0
            assert np.all(available == available[0])
            assert bool(batch["find_virial"]) == bool(available[0])
            counts += np.bincount(labels, minlength=5)
            mixed |= np.unique(labels).size > 1
    finally:
        owner.close()
    eligible = 3 if batch_size == "filter:12" else 5
    np.testing.assert_allclose(
        counts[:eligible] / counts.sum(), 1 / eligible, atol=0.025
    )
    assert counts[eligible:].sum() == 0
    if batch_size == "mix:50":
        assert mixed


@pytest.mark.parametrize("num_workers", [0, 1])
def test_uniform_numpy_keeps_native_cursors_across_loader_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, num_workers: int
) -> None:
    from deepmd.pt.utils import (
        env,
    )

    monkeypatch.setattr(env, "NUM_WORKERS", num_workers)
    np.savetxt(tmp_path / "type.raw", [0], fmt="%d")
    set_path = tmp_path / "set.000"
    set_path.mkdir()
    np.save(set_path / "coord.npy", np.arange(24, dtype=float).reshape(8, 3))
    np.save(set_path / "box.npy", np.tile(np.eye(3).reshape(1, 9), (8, 1)))
    config = {
        "systems": [str(tmp_path), str(tmp_path)],
        "batch_size": [7, 8],
        "auto_prob": "prob_uniform",
    }
    data = create_dataset(config, ["O"])
    loader = create_dataloader(data, config, seed=7)
    try:
        np.testing.assert_allclose(loader.probabilities, [2 / 3, 1 / 3])
        np.testing.assert_allclose(
            loader.probabilities * data.mean_batch_nframes, [8 / 3, 8 / 3]
        )
        # Deterministic source selection exposes short tails across outer passes.
        loader.loader.sampler.weights[:] = torch.tensor(
            [1.0, 0.0], dtype=torch.float64, device="cpu"
        )
        sizes = [batch["coord"].shape[0] for _ in range(2) for batch in loader]
        assert sizes == [7, 1, 7, 1, 7, 1]
        workers = tuple(loader.loader._iterator._workers) if num_workers else ()
    finally:
        loader.close()
    assert all(not worker.is_alive() for worker in workers)


@pytest.mark.parametrize("backend", ["pt", "pt_expt"])
def test_uniform_group_combines_numpy_and_lmdb_systems(
    uniform_sources: tuple[list[str], list[np.ndarray]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    from deepmd.pt.utils import (
        env,
    )

    monkeypatch.setattr(env, "NUM_WORKERS", 0)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    paths, _ = uniform_sources
    numpy_path = tmp_path / "numpy"
    set_path = numpy_path / "set.000"
    set_path.mkdir(parents=True)
    np.savetxt(numpy_path / "type.raw", [0], fmt="%d")
    np.save(set_path / "coord.npy", np.zeros((2, 3), dtype=np.float64))
    np.save(set_path / "box.npy", np.tile(np.eye(3).reshape(1, 9), (2, 1)))
    np.save(set_path / "energy.npy", np.full((2, 1), 5.0, dtype=np.float64))
    config = {
        "systems": [str(numpy_path), *paths[:2]],
        "batch_size": [3, 2, 2],
        "auto_prob": "prob_uniform",
    }
    requirements = [
        DataRequirementItem("energy", 1, atomic=False, must=True, high_prec=True)
    ]
    if backend == "pt":
        data = create_dataset(config, ["O", "H"])
        data.add_data_requirement(requirements)
        owner = create_dataloader(data, config, seed=4)
        batches = chain.from_iterable(repeat(owner))
    else:
        data = get_data(
            config,
            0,
            ["O", "H"],
            None,
            seed=4,
            lmdb_factory=lambda path, size, auto_prob: LmdbDataSystem(
                path, ["O", "H"], size, auto_prob, seed=4, num_workers=0
            ),
        )
        data.add_data_requirements(requirements)
        owner = data
        batches = (data.get_batch() for _ in repeat(None))
    counts = np.zeros(6, dtype=np.int64)
    try:
        assert owner.children[0].uniform_sampling_mass == 0.5
        for batch in islice(batches, 2000):
            labels = np.asarray(batch["energy"]).reshape(-1).astype(int)
            counts += np.bincount(labels, minlength=6)
    finally:
        owner.close()
    np.testing.assert_allclose(counts[[0, 1, 2, 3, 5]] / counts.sum(), 0.2, atol=0.025)
    assert counts[4] == 0


@pytest.mark.parametrize("grouped", [False, True])
def test_multitask_defaults_match_native_pt_sizes(
    uniform_sources: tuple[list[str], list[np.ndarray]], grouped: bool
) -> None:
    paths, _ = uniform_sources
    first = {"systems": paths[0], "batch_size": 1}
    configs = {
        "first": [{**first, "prob": 0.0}, {**first, "prob": 1.0}] if grouped else first,
        "second": {
            "systems": paths[1:],
            "batch_size": "filter:12",
            "auto_prob": "prob_uniform",
        },
    }
    expected = [1 / 3, 2 / 3] if grouped else [0.2, 0.8]

    def unused_epoch_length(key: str) -> int:
        raise AssertionError(
            f"Default model probabilities must not read epoch length: {key}"
        )

    for backend in ("pt", "pt_expt"):
        datasets = {
            key: (
                create_dataset(config, ["O", "H"])
                if backend == "pt"
                else get_data(
                    config,
                    0,
                    ["O", "H"],
                    None,
                    lmdb_factory=lambda path, size, auto_prob: LmdbDataSystem(
                        path, ["O", "H"], size, auto_prob, num_workers=0
                    ),
                )
            )
            for key, config in configs.items()
        }
        try:
            schedule = resolve_step_schedule(
                {"numb_steps": 5},
                multi_task=True,
                model_keys=list(configs),
                training_data=datasets,
                epoch_length=unused_epoch_length,
            )
            np.testing.assert_allclose(schedule.model_prob, expected)
        finally:
            for data in datasets.values():
                data.close()


@pytest.mark.parametrize("backend", ["pt", "pt_expt"])
def test_uniform_distributed_sources_use_the_queued_global_step(
    uniform_sources: tuple[list[str], list[np.ndarray]],
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    paths, _ = uniform_sources
    config = {"systems": paths, "batch_size": "mix:30", "auto_prob": "prob_uniform"}
    requirements = [
        DataRequirementItem("energy", 1, atomic=False, must=True, high_prec=True)
    ]
    owners, iterators = [], []
    for rank in range(3):
        if backend == "pt":
            data = create_dataset(config, ["O", "H"])
            data.add_data_requirement(requirements)
            owner = create_dataloader(data, config, seed=12, rank=rank, world_size=3)
            iterator = chain.from_iterable(repeat(owner))
        else:
            data = get_data(
                config,
                0,
                ["O", "H"],
                None,
                seed=12,
                lmdb_factory=lambda path, size, auto_prob: LmdbDataSystem(
                    path,
                    ["O", "H"],
                    size,
                    auto_prob,
                    seed=12,
                    rank=rank,
                    world_size=3,
                    num_workers=0,
                ),
            )
            data.add_data_requirements(requirements)
            data.use_ragged_batches(True)
            owner = data
            iterator = (source.get_batch() for source in repeat(data))
        owners.append(owner)
        iterators.append(iterator)
    counts = np.zeros(5, dtype=np.int64)
    try:
        for _ in range(1000):
            masses = [
                [child.uniform_sampling_mass for child in owner.children]
                for owner in owners
            ]
            np.testing.assert_allclose(masses, np.tile(masses[0], (3, 1)))
            batches = [next(iterator) for iterator in iterators]
            labels = [
                np.asarray(batch["energy"]).reshape(-1).astype(int) for batch in batches
            ]
            sources = [
                0 if values[0] == 0 else 2 if values[0] == 4 else 1 for values in labels
            ]
            assert sources[0] == sources[1] == sources[2]
            mean_frames = np.mean([len(values) for values in labels])
            assert masses[0][sources[0]] * mean_frames == pytest.approx(
                [1, 3, 1][sources[0]]
            )
            counts += np.bincount(np.concatenate(labels), minlength=5)
    finally:
        for owner in owners:
            owner.close()
    np.testing.assert_allclose(counts / counts.sum(), 0.2, atol=0.035)
