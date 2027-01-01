# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame selection, field layout and statistics of LMDB training sources."""

import os
import tempfile
import unittest
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.data.batch import (
    next_training_batch,
    normalize_batch,
    split_batch,
)
from deepmd.data.fields import (
    DataRequirementItem,
    condition_fields,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.samples import (
    make_stat_input,
)
from deepmd.data.sources import (
    DataSelection,
)

from ....cases.data.lmdb import (
    training_array,
    training_frame,
    write_lmdb,
    write_mixed_lmdb,
    write_training_lmdb,
)

pytestmark = pytest.mark.cpu_ci


class TestLmdbTrainingData(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        self.lmdb_path = os.path.join(self.tmpdir, "test.lmdb")

    def _charge_data(self, charge_spin: np.ndarray) -> LmdbDataSystem:
        path = os.path.join(self.tmpdir, f"charge-{charge_spin[0, 0]}.lmdb")
        frame = training_frame(6, 0)
        frame["charge_spin"] = training_array(charge_spin)
        metadata = {
            "nframes": 1,
            "frame_idx_fmt": "012d",
            "system_info": {"formula": "O3H3", "natoms": [3, 3], "nframes": 1},
        }
        write_lmdb(path, metadata, [frame])
        data = LmdbDataSystem(path, ["O", "H"], batch_size=1, seed=0)
        self.addCleanup(data.close)
        data.add_data_requirements(
            condition_fields(
                dim_fparam=0, dim_aparam=0, has_charge_spin=True, has_spin=False
            )
        )
        data.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        return data

    def test_unaddressable_charge_state_is_rejected(self) -> None:
        """A stored condition must index a valid row before model execution."""
        fractional = np.nextafter(np.longdouble(1), np.longdouble(2))
        for state, message in (
            (np.array([[False, True]]), "real integers"),
            (np.array([[1j, 1.0]]), "real integers"),
            (np.array([[fractional, 1.0]]), "charge must be an integer"),
            (np.array([[0.0, 100.0]]), r"multiplicity must lie in \[0, 100\)"),
        ):
            with self.subTest(charge_spin=state.tolist()):
                ds = self._charge_data(state)
                with self.assertRaisesRegex(ValueError, message):
                    normalize_batch(ds.get_batch())

    def test_addressable_charge_state_survives_the_batch(self) -> None:
        ds = self._charge_data(np.array([[-1.0, 3.0]]))
        inputs, labels = split_batch(normalize_batch(ds.get_batch()))
        assert "atype" in inputs and "coord" in inputs
        assert "natoms" in labels and "force" in labels
        np.testing.assert_allclose(
            np.reshape(inputs["charge_spin"], (-1, 2)), [[-1.0, 3.0]]
        )

    def test_parallel_prefetch_matches_serial_order(self) -> None:
        """Worker processes preserve sampler order and values across epochs."""
        write_training_lmdb(self.lmdb_path, nframes=8, natoms=256)
        readers = []
        for workers in (0, 2):
            reader = LmdbDataSystem(
                self.lmdb_path, ["O", "H"], batch_size=2, seed=7, num_workers=workers
            )
            self.addCleanup(reader.close)
            readers.append(reader)
        serial, parallel = readers
        for _ in range(6):
            expected = serial.get_batch()
            actual = parallel.get_batch()
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                np.testing.assert_array_equal(actual[key], value, err_msg=key)
            for key in ("natoms", "real_natoms_vec"):
                self.assertEqual(actual[key].dtype, np.int64)
                np.testing.assert_array_equal(actual[key][:, 0], 256)
            self.assertFalse(
                np.shares_memory(actual["natoms"], actual["real_natoms_vec"])
            )
            pending = parallel._batch_iterator._futures
            self.assertIsNotNone(pending)
            self.assertLessEqual(len(pending), 2)
        with self.assertRaisesRegex(RuntimeError, "before reading"):
            parallel.add_data_requirements([DataRequirementItem("late_label", 1)])

    def test_missing_mandatory_model_input_is_rejected(self) -> None:
        """A required model input cannot silently become a zero-filled batch."""
        write_training_lmdb(self.lmdb_path, nframes=8, natoms=6)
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

    def test_ragged_filter_uses_the_consumed_pass_length(self) -> None:
        """Prefetching a shorter pass cannot hide the last acceptable frame."""
        sizes = [6] * 4 + [9] * 4 + [12] * 2
        frames = []
        for index, natoms in enumerate(sizes):
            frame = training_frame(natoms, index)
            coord = np.zeros((natoms, 3))
            if index == 3:
                coord[:, 0] = np.arange(natoms)
            frame["coords"] = training_array(coord)
            frame["cells"] = training_array(20.0 * np.eye(3))
            frames.append(frame)
        write_mixed_lmdb(self.lmdb_path, sizes, frames)
        for workers in (0, 2):
            with self.subTest(num_workers=workers):
                data = LmdbDataSystem(
                    self.lmdb_path, ["O", "H"], "mix:24", seed=1, num_workers=workers
                )
                self.addCleanup(data.close)
                data.use_ragged_batches(True)
                data.add_data_requirements(
                    [
                        DataRequirementItem(
                            "pair_margin", 1, default=0.5, source_policy="derived"
                        )
                    ]
                )
                # The two shuffles pack five and four batches. Frame 3 is
                # the only valid frame and comes last in the first pass.
                self.assertEqual(data.get_batch_pass_length(), 5)
                with patch.object(data, "get_batch", wraps=data.get_batch) as read:
                    batch = next_training_batch(data, filter_enabled=True)
                self.assertEqual(read.call_count, 5)
                self.assertIsInstance(batch["pair_margin"], np.ndarray)
                self.assertEqual(batch["pair_margin"].size, 1)
                self.assertGreaterEqual(batch["pair_margin"].item(), 1.0)
                np.testing.assert_array_equal(batch["coord"][:, 0], np.arange(6))
                self.assertEqual(data.get_batch_pass_length(), 5)
                data.get_batch()
                self.assertEqual(data.get_batch_pass_length(), 4)

    def test_validation_and_neighbor_stats_use_filtered_keys(self) -> None:
        """Discarded frames have a different boundary condition and no Hessian."""
        path = os.path.join(self.tmpdir, "filtered.lmdb")
        nlocs = [4, 3, 4, 3, 4, 3]
        frames = [training_frame(nloc, i) for i, nloc in enumerate(nlocs)]
        for index, frame in enumerate(frames):
            if nlocs[index] == 3:
                frame["hessian"] = training_array(np.eye(9) * index)
            else:
                del frame["cells"]
        write_mixed_lmdb(path, nlocs, frames)
        selection = DataSelection({"systems": path, "batch_size": "filter:3"})
        data = selection.open(["O", "H"])
        self.addCleanup(data.close)
        data.add_data_requirements(
            [DataRequirementItem("hessian", 1, must=True, special_shape="hessian")]
        )
        (view,) = data.data_systems
        self.assertTrue(view.pbc)
        np.testing.assert_array_equal(view.get_test()["hessian"][:, 0], [1, 3, 5])
        stats = selection.neighbor_data(["O", "H"])
        for source in stats.sources:
            self.addCleanup(source.close)
        self.assertEqual(
            [types.shape[1] for _, types, _, _ in stats.iter_neighbor_sets()], [3]
        )

    def test_stat_batches_cover_each_atom_count_independently(self) -> None:
        """Both partial tails survive, and the next pass begins at frame zero."""
        sizes = [6] * 5 + [9] * 5
        frames = [training_frame(nloc, i) for i, nloc in enumerate(sizes)]
        write_mixed_lmdb(self.lmdb_path, sizes, frames)
        data = LmdbDataSystem(self.lmdb_path, ["O", "H"], batch_size=2, seed=0)
        self.addCleanup(data.close)
        self.assertEqual(data.get_nsystems(), 1)
        self.assertEqual(data.get_stat_nsystems(), 2)
        for nloc_index, nloc in enumerate((6, 9)):
            shapes = [
                batch["atype"].shape for batch in data.iter_stat_batches(nloc_index)
            ]
            self.assertEqual(shapes, [(2, nloc), (2, nloc), (1, nloc)])
        for cap, count in ((2, 4), (10, 5)):
            samples = make_stat_input(data, nbatches=cap)
            self.assertEqual(
                [sample["atype"].shape for sample in samples],
                [(count, 6), (count, 9)],
            )
            for start, sample in zip((0, 5), samples, strict=True):
                expected = [
                    np.frombuffer(frame["coords"]["data"])[0]
                    for frame in frames[start : start + count]
                ]
                actual = sample["coord"].reshape(count, -1)[:, 0]
                np.testing.assert_array_equal(
                    actual, np.asarray(expected, dtype=actual.dtype)
                )
