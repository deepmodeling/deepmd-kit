# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB group sampling, validation and distributed padding."""

import os
import tempfile
import unittest
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.data import random as dp_random
from deepmd.data.group import (
    GroupedDataSystem,
    iter_data_sources,
)
from deepmd.data.samples import (
    make_stat_input,
)
from deepmd.data.sampling import (
    compute_total_numb_batch,
)
from deepmd.data.sources import (
    get_data,
    get_neighbor_stat_data,
)

from ....cases.training.lmdb_training import (
    _create_test_lmdb,
)
from ...support.sampling import preserve_data_rng as preserve_data_rng


@pytest.mark.usefixtures("preserve_data_rng")
class TestLmdbDatasetGroups(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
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
            data = get_data(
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
        self.assertEqual(set(sequences[0]), {6, 8})

    def test_multiple_paths_and_recursive_parent_use_flat_sampling(self) -> None:
        for systems in ([self.first, self.parent], self.directory):
            with self.subTest(systems=systems):
                data = get_data(
                    {"systems": systems, "batch_size": 1, "auto_prob": "prob_sys_size"},
                    ["O", "H"],
                    seed=0,
                )
                self.addCleanup(data.close)
                self.assertIsInstance(data, GroupedDataSystem)
                np.testing.assert_allclose(data.sys_probs, [0.2, 0.8])
                shapes = {data.get_batch()["coord"].shape[1] for _ in range(20)}
                self.assertEqual(shapes, {6, 8})

    def test_group_probability_and_statistics_keep_sources_separate(self) -> None:
        data = get_data(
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
        data = get_data(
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
            data = get_data(
                {"systems": paths, "batch_size": 1},
                ["O", "H"],
                seed=0,
                rank=rank,
                world_size=2,
            )
            self.addCleanup(data.close)
            counts = data.get_epoch_batch_counts(world_size=2)
            np.testing.assert_array_equal(counts, [1, 1])
            self.assertEqual(compute_total_numb_batch(counts, data.sys_probs), 2)

    def test_neighbor_statistics_visit_both_lmdbs(self) -> None:
        data = get_neighbor_stat_data(
            {"systems": [self.first, self.parent], "batch_size": 1}, ["O", "H"]
        )
        for source in data.sources:
            self.addCleanup(source.close)
        self.assertEqual(data.get_ntypes(), 2)
        self.assertEqual(
            [types.shape[1] for _, types, _, _ in data.iter_neighbor_sets()], [6, 8]
        )
