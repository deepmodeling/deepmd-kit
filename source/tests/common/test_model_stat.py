# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for backend-agnostic statistics sampling helpers."""

import gc
import shutil
import tempfile
import unittest
import weakref
from pathlib import (
    Path,
)

import numpy as np

from deepmd.dpmodel.utils.lmdb_data_system import (
    LmdbDataSystem,
)
from deepmd.dpmodel.utils.stat import (
    collect_observed_types,
    compute_output_stats,
)
from deepmd.utils.data import (
    DataRequirementItem,
    DeepmdData,
    min_pair_dist_requirement,
)
from deepmd.utils.data_group import (
    GroupedDataSystem,
)
from deepmd.utils.data_system import (
    DeepmdDataSystem,
)
from deepmd.utils.model_stat import (
    _append_missing_type_frames_for_pool,
    accumulate_sampled_coverage,
    batches_are_compatible,
    collect_batches,
    frame_label_signature,
    group_compatible_batches,
    make_stat_input,
    partition_frames_by_label_availability,
    select_missing_type_batches,
    supplement_missing_type_entries,
)

from .mixed_type_data import (
    create_mixed_type_lmdb,
    write_mixed_npy_system,
)


def _assert_counts_match_types(sampled: list[dict], ntypes: int) -> None:
    """Verify every frame's real_natoms_vec matches its actual atom types."""
    for entry in sampled:
        atypes = np.asarray(entry["atype"])
        counts = np.asarray(entry["real_natoms_vec"])[:, 2:]
        assert atypes.shape[0] == counts.shape[0]
        for frame_types, frame_counts in zip(atypes, counts, strict=True):
            real_types = frame_types[frame_types >= 0]
            expected = np.bincount(real_types, minlength=ntypes)
            np.testing.assert_array_equal(frame_counts, expected)


def _pack_collected_batches(all_stat: dict) -> list[dict]:
    """Pack ``collect_batches(..., merge_sys=False)`` output like TF EnerModel."""
    from deepmd.dpmodel.utils.batch import (
        normalize_batch,
    )

    first_key = next(iter(all_stat.keys()))
    nsystems = len(all_stat[first_key])
    sampled = []
    for sys_idx in range(nsystems):
        merged = {}
        for key, values in all_stat.items():
            sys_values = values[sys_idx]
            if isinstance(sys_values[0], np.ndarray):
                if sys_values[0].ndim >= 2:
                    merged[key] = np.concatenate(sys_values, axis=0)
                else:
                    merged[key] = sys_values[0]
            else:
                merged[key] = sys_values[0]
        sampled.append(normalize_batch(merged))
    return sampled


class _FakeMixedData:
    """Minimal multi-system data wrapper exposing stat coverage hooks."""

    def __init__(self, real_types: np.ndarray | None = None) -> None:
        if real_types is None:
            real_types = np.array([[0, -1], [1, -1]], dtype=np.int32)
        self.real_types = real_types
        self.read_frames: list[int] = []

    def get_nsystems(self) -> int:
        """Return the number of systems."""
        return 1

    def get_batch(self, sys_idx: int | None = None) -> dict:
        """Return the initially sampled batch that misses one type."""
        assert sys_idx == 0
        return {
            "coord": np.zeros((1, 6), dtype=np.float32),
            "type": np.array([[0, -1]], dtype=np.int32),
            "box": np.eye(3, dtype=np.float32).reshape(1, 9),
            "real_natoms_vec": np.array([[2, 2, 1, 0]], dtype=np.int32),
            "natoms_vec": np.array([2, 2, 1, 0], dtype=np.int32),
            "default_mesh": np.array([], dtype=np.int32),
            "find_energy": np.float32(1.0),
            "energy": np.array([[0.0]], dtype=np.float64),
        }

    def get_stat_type_coverage(
        self, sys_idx: int
    ) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
        """Return per-type counts and candidate tokens."""
        assert sys_idx == 0
        counts = np.array(
            [int((self.real_types == 0).sum()), int((self.real_types == 1).sum())],
            dtype=np.int64,
        )
        candidates = [
            [(0, int(i)) for i in np.flatnonzero((self.real_types == t).any(axis=1))]
            for t in range(2)
        ]
        return counts, candidates

    def get_stat_frame_batch(self, sys_idx: int, token: tuple[int, int]) -> dict:
        """Return one candidate frame in ordinary batch layout."""
        assert sys_idx == 0
        _, frame_idx = token
        self.read_frames.append(frame_idx)
        return {
            "coord": np.zeros((1, 6), dtype=np.float32),
            "type": np.array([[1, -1]], dtype=np.int32),
            "box": np.eye(3, dtype=np.float32).reshape(1, 9),
            "real_natoms_vec": np.array([[2, 2, 0, 1]], dtype=np.int32),
            "natoms_vec": np.array([2, 2, 1, 0], dtype=np.int32),
            "default_mesh": np.array([], dtype=np.int32),
            "find_energy": np.float32(1.0),
            "energy": np.array([[1.0]], dtype=np.float64),
        }


class _FilteredMixedData(_FakeMixedData):
    """Keep the initial type-zero sample valid while filtering candidates."""

    def __init__(self) -> None:
        super().__init__(np.array([[0, -1], [1, -1], [1, -1]], dtype=np.int32))

    def get_nbatches(self) -> list[int]:
        return [3]

    def get_batch(self, sys_idx: int | None = None) -> dict:
        batch = super().get_batch(sys_idx)
        batch["pair_margin"] = np.array([[2.0]])
        batch["find_pair_margin"] = np.float32(1.0)
        return batch

    def get_stat_frame_batch(self, sys_idx: int, token: tuple[int, int]) -> dict:
        _, frame_idx = token
        batch = super().get_stat_frame_batch(sys_idx, token)
        batch["pair_margin"] = np.array([[0.2 if frame_idx == 1 else 2.0]])
        batch["find_pair_margin"] = np.float32(1.0)
        return batch


class _UnsupportedMixedData:
    """Custom mixed-type data source without coverage hooks."""

    def get_nsystems(self) -> int:
        return 1

    def get_batch(self, sys_idx: int | None = None) -> dict:
        assert sys_idx == 0
        return {
            "coord": np.zeros((1, 6), dtype=np.float32),
            "type": np.array([[0, -1]], dtype=np.int32),
            "box": np.eye(3, dtype=np.float32).reshape(1, 9),
            "real_natoms_vec": np.array([[2, 2, 1, 0]], dtype=np.int32),
            "natoms_vec": np.array([2, 2, 1, 0], dtype=np.int32),
            "default_mesh": np.array([], dtype=np.int32),
            "find_energy": np.float32(1.0),
            "energy": np.array([[0.0]], dtype=np.float64),
        }


class TestModelStatSamplingCoverage(unittest.TestCase):
    """Mixed-type make_stat_input should cover types beyond initial batches."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir)

    def test_make_stat_input_appends_missing_mixed_type_frame(self) -> None:
        """Append a representative frame when the first batch misses a type."""
        data = _FakeMixedData()
        sampled = make_stat_input(data, nbatches=1)

        self.assertEqual(len(sampled), 1)
        counts = sampled[0]["real_natoms_vec"][:, 2:].sum(axis=0)
        self.assertTrue(np.all(counts > 0))
        self.assertEqual(sampled[0]["atype"].shape, (2, 2))
        self.assertEqual(sampled[0]["energy"].shape[0], 2)
        self.assertNotIn("fid", sampled[0])

    def test_filtered_statistics_try_later_rare_type_frames(self) -> None:
        """A rejected first representative must not hide a valid rare type."""
        for threshold, expected_reads in [(0.0, [1]), (0.5, [1, 2])]:
            with self.subTest(min_pair_dist=threshold):
                data = _FilteredMixedData()
                sampled = make_stat_input(data, nbatches=1, min_pair_dist=threshold)
                counts = sampled[0]["real_natoms_vec"][:, 2:].sum(axis=0)
                np.testing.assert_array_equal(counts, [1, 1])
                self.assertEqual(data.read_frames, expected_reads)
                if threshold:
                    self.assertTrue(np.all(sampled[0]["pair_margin"] >= 1.0))

    def test_real_npy_standard_and_mixed_batch_fit_bias(self) -> None:
        """Real NPY batches match layout under standard and mixed:1 batching."""
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "npy_real",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": [7.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [10.0],
                },
            ],
            type_map=["C", "O"],
        )
        for batch_size in (1, "mixed:1"):
            with self.subTest(batch_size=batch_size):
                data = DeepmdDataSystem(
                    [str(sys_dir)],
                    batch_size=batch_size,
                    test_size=1,
                    type_map=["C", "O"],
                )
                data.add("energy", 1, atomic=False, must=False, high_prec=True)

                sampled = make_stat_input(data, nbatches=1)
                total_counts = sum(
                    s["real_natoms_vec"][:, 2:].sum(axis=0) for s in sampled
                )
                self.assertTrue(np.all(total_counts > 0))
                bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

                # Also exercise the TF collect_batches entry point on real NPY data.
                data_tf = DeepmdDataSystem(
                    [str(sys_dir)],
                    batch_size=batch_size,
                    test_size=1,
                    type_map=["C", "O"],
                )
                data_tf.add("energy", 1, atomic=False, must=False, high_prec=True)
                all_stat = collect_batches(data_tf, nbatches=1, merge_sys=False)
                packed = _pack_collected_batches(all_stat)
                tf_bias, _ = compute_output_stats(packed, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(tf_bias["energy"].ravel(), [3.5, 6.5])

    def test_real_npy_label_availability_preserved(self) -> None:
        """Never mix labeled and unlabeled frames or fabricate energy equations."""
        # Case 1: C-C labeled (7.0), rare C-O unlabeled -> C bias stays 3.5, O observed.
        sys_labeled_cc = write_mixed_npy_system(
            self.tmpdir / "npy_labeled_cc",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": [7.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": None,
                },
            ],
            type_map=["C", "O"],
        )
        data = DeepmdDataSystem(
            [str(sys_labeled_cc)], batch_size=1, test_size=1, type_map=["C", "O"]
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        sampled = make_stat_input(data, nbatches=1)
        self.assertEqual(len(sampled), 2)
        self.assertTrue(bool(sampled[0]["find_energy"]))
        self.assertFalse(bool(sampled[1]["find_energy"]))
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 0.0])

        # Case 2: C-C unlabeled, rare C-O labeled (7.0) -> C-C zero must not enter fit.
        sys_labeled_co = write_mixed_npy_system(
            self.tmpdir / "npy_labeled_co",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": None,
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [7.0],
                },
            ],
            type_map=["C", "O"],
        )
        data = DeepmdDataSystem(
            [str(sys_labeled_co)], batch_size=1, test_size=1, type_map=["C", "O"]
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        sampled = make_stat_input(data, nbatches=1)
        self.assertEqual(len(sampled), 2)
        self.assertFalse(bool(sampled[0]["find_energy"]))
        self.assertTrue(bool(sampled[1]["find_energy"]))
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 3.5])

        # Case 3: unlabeled C-O followed by labeled C-O -> prefer the labeled frame.
        sys_later_labeled = write_mixed_npy_system(
            self.tmpdir / "npy_later_labeled",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": [7.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": None,
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [10.0],
                },
            ],
            type_map=["C", "O"],
        )
        data = DeepmdDataSystem(
            [str(sys_later_labeled)], batch_size=1, test_size=1, type_map=["C", "O"]
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        sampled = make_stat_input(data, nbatches=1)
        self.assertEqual(len(sampled), 1)
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_real_npy_integral_float_atom_types_with_type_map_remap(self) -> None:
        """Integral float real_atom_types.npy works with named type_map remapping."""
        # System type_map is ["O", "C"]; model type_map is ["C", "O"].
        # So raw 1.0 -> C (0), raw 0.0 -> O (1), raw -1.0 -> padding (-1).
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "npy_float_types",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[1.0, 1.0, -1.0]], dtype=np.float64),
                    "energy": [7.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 5.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[1.0, 0.0, -1.0]], dtype=np.float64),
                    "energy": [10.0],
                },
            ],
            type_map=["O", "C"],
            type_raw=[0, 0, 0],
        )
        data = DeepmdDataSystem(
            [str(sys_dir)], batch_size=1, test_size=1, type_map=["C", "O"]
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        sampled = make_stat_input(data, nbatches=1)
        self.assertEqual(len(sampled), 1)
        counts = sampled[0]["real_natoms_vec"][:, 2:].sum(axis=0)
        np.testing.assert_array_equal(counts, [3, 1])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_real_lmdb_and_grouped_data_systems_cover_rare_types(self) -> None:
        """Real LMDB and grouped NPY+LMDB sources cover rare types and fit bias."""
        lmdb_frames = [
            {
                "atom_types": [0, 0],
                "coord": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                "energy": 7.0,
            }
            for _ in range(10)
        ] + [
            # Too-close rare C-O frame (distance 0.2) followed by valid C-O frame.
            {
                "atom_types": [0, 1],
                "coord": [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]],
                "energy": 999.0,
            },
            {
                "atom_types": [0, 1],
                "coord": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
                "energy": 10.0,
            },
        ]
        lmdb_path = create_mixed_type_lmdb(
            self.tmpdir / "rare.lmdb", lmdb_frames, type_map=["C", "O"]
        )

        # Standalone LMDB with both bounded (1-batch) and full (12-batch) budgets.
        for nbatches in (1, 12):
            with self.subTest(mode="lmdb_unfiltered", nbatches=nbatches):
                lmdb_ds = LmdbDataSystem(
                    str(lmdb_path), ["C", "O"], batch_size=1, num_workers=0
                )
                lmdb_ds.add_data_requirements(
                    [
                        DataRequirementItem(
                            "energy", 1, atomic=False, must=False, high_prec=True
                        )
                    ]
                )
                try:
                    sampled = make_stat_input(lmdb_ds, nbatches=nbatches)
                    counts = sum(
                        s["real_natoms_vec"][:, 2:].sum(axis=0) for s in sampled
                    )
                    self.assertTrue(np.all(counts > 0))
                finally:
                    lmdb_ds.close()

        # Filtered LMDB skips the close-contact rare frame and picks the valid one.
        lmdb_filtered = LmdbDataSystem(
            str(lmdb_path), ["C", "O"], batch_size=1, num_workers=0
        )
        lmdb_filtered.add_data_requirements(
            [
                DataRequirementItem(
                    "energy", 1, atomic=False, must=False, high_prec=True
                ),
                min_pair_dist_requirement(0.5),
            ]
        )
        try:
            sampled = make_stat_input(lmdb_filtered, nbatches=1, min_pair_dist=0.5)
            self.assertTrue(np.all(sampled[0]["pair_margin"] >= 1.0))
            bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
            np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])
        finally:
            lmdb_filtered.close()

        # Grouped NPY + LMDB with source-specific filter policies (filtered NPY,
        # unfiltered LMDB) must neither raise AttributeError nor lose coverage.
        npy_dir = write_mixed_npy_system(
            self.tmpdir / "grouped_npy",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": [7.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 0.2, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [500.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [10.0],
                },
            ],
            type_map=["C", "O"],
        )
        lmdb_clean_path = create_mixed_type_lmdb(
            self.tmpdir / "grouped_clean.lmdb",
            [
                {
                    "atom_types": [0, 0],
                    "coord": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                    "energy": 7.0,
                },
                {
                    "atom_types": [0, 1],
                    "coord": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
                    "energy": 10.0,
                },
            ],
            type_map=["C", "O"],
        )
        npy_child = DeepmdDataSystem(
            [str(npy_dir)], batch_size=1, test_size=1, type_map=["C", "O"]
        )
        npy_child.add_data_requirements(
            [
                DataRequirementItem(
                    "energy", 1, atomic=False, must=False, high_prec=True
                ),
                min_pair_dist_requirement(0.5),
            ]
        )
        lmdb_child = LmdbDataSystem(
            str(lmdb_clean_path), ["C", "O"], batch_size=1, num_workers=0
        )
        lmdb_child.add_data_requirements(
            [DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True)]
        )
        grouped = GroupedDataSystem([npy_child, lmdb_child], [0.5, 0.5], seed=0)
        grouped.set_filter_enabled([True, False])
        try:
            sampled = make_stat_input(grouped, nbatches=1, min_pair_dist=0.5)
            self.assertEqual(len(sampled), 2)
            for sys_sample in sampled:
                counts = sys_sample["real_natoms_vec"][:, 2:].sum(axis=0)
                self.assertTrue(np.all(counts > 0))
            bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
            np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])
        finally:
            grouped.close()

    def test_real_npy_mixed_systems_two_systems_same_and_different_sizes(self) -> None:
        """Real batch_size='mixed:1' covers a rare second system of any atom count."""
        sys_cc = write_mixed_npy_system(
            self.tmpdir / "mixed_sys_cc",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0, 0]], dtype=np.int32),
                    "energy": [10.5],
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0, 0],
        )
        sys_co_small = write_mixed_npy_system(
            self.tmpdir / "mixed_sys_co_small",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [10.0],
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        # Force random mixed sampling to draw only from sys_cc (sys_probs=[1, 0]).
        data = DeepmdDataSystem(
            [str(sys_cc), str(sys_co_small)],
            batch_size="mixed:1",
            test_size=1,
            type_map=["C", "O"],
            sys_probs=[1.0, 0.0],
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)

        sampled = make_stat_input(data, nbatches=1)
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_select_missing_type_batches_bounds_incompatible_fallback_retention(
        self,
    ) -> None:
        """All-incompatible fallback scans retain at most one batch per missing type."""

        class _TrackedBatch(dict):
            """Weak-referenceable batch dict for tracking live retention."""

        # Candidate layout: 2 missing types (1 and 2); type 0 is already covered.
        # Every candidate is layout-incompatible with the base batch.
        specs: list[tuple[list[int], float, float]] = []
        # 20 unlabeled type-1 frames, then earliest labeled winner (energy=11.0),
        # then 15 later labeled type-1 frames that should neither replace the
        # winner nor stay retained in memory.
        specs.extend(([0, 1, 0], 0.0, 0.0) for _ in range(20))
        specs.append(([0, 1, 0], 1.0, 11.0))
        specs.extend(([0, 1, 0], 1.0, 99.0) for _ in range(15))
        # 10 unlabeled frames covering both type 1 and type 2, followed by a
        # labeled type-2 winner (energy=22.0) and 10 more unlabeled type-2 frames.
        specs.extend(([0, 1, 1], 0.0, 0.0) for _ in range(10))
        specs.append(([0, 0, 1], 1.0, 22.0))
        specs.extend(([0, 0, 1], 0.0, 0.0) for _ in range(10))

        candidate_frames = [
            [],
            [idx for idx, (counts, _, _) in enumerate(specs) if counts[1] > 0],
            [idx for idx, (counts, _, _) in enumerate(specs) if counts[2] > 0],
        ]
        batch_refs: list[weakref.ReferenceType[_TrackedBatch]] = []
        peak_live = 0
        append_calls = 0

        def _load_candidate(token: int) -> tuple[_TrackedBatch, np.ndarray]:
            nonlocal peak_live
            gc.collect()
            live_now = sum(ref() is not None for ref in batch_refs)
            peak_live = max(peak_live, live_now)
            counts_list, find_energy, energy = specs[token]
            counts = np.asarray(counts_list, dtype=np.int64)
            batch = _TrackedBatch(
                coord=np.zeros((1, 12), dtype=np.float64),
                find_energy=np.float32(find_energy),
                energy=np.array([[energy]], dtype=np.float64),
                real_natoms_vec=np.array([[2, 2, *counts_list]], dtype=np.int32),
            )
            batch_refs.append(weakref.ref(batch))
            return batch, counts

        def _append_to_base(_batch: dict) -> None:
            nonlocal append_calls
            append_calls += 1

        extra_batches = select_missing_type_batches(
            np.array([2, 0, 0], dtype=np.int64),
            np.array([2, 46, 21], dtype=np.int64),
            candidate_frames,
            load_candidate=_load_candidate,
            is_compatible=lambda _batch: False,
            append_to_base=_append_to_base,
        )

        self.assertEqual(append_calls, 0)
        self.assertEqual(len(batch_refs), len(specs))
        # Bounded by len(missing_types) == 2, never growing with len(specs) == 57.
        self.assertLessEqual(peak_live, 2)
        self.assertEqual(len(extra_batches), 2)
        self.assertTrue(all(bool(b["find_energy"]) for b in extra_batches))
        np.testing.assert_allclose(
            sorted(float(b["energy"].item()) for b in extra_batches),
            [11.0, 22.0],
        )
        covered = sum(b["real_natoms_vec"][:, 2:].sum(axis=0) for b in extra_batches)
        self.assertTrue(np.all(covered[1:] > 0))

    def test_real_npy_mixed_all_incompatible_bounds_retention_and_preserves_labels(
        self,
    ) -> None:
        """Mixed-layout NPY fallback bounds retained arrays while keeping labels."""
        # Sampled system has 2 atoms (C-C); rare-type system has 4 atoms
        # (C-C-C-O) so every singleton from get_stat_frame_batch() has width 4
        # and is layout-incompatible with the 2-atom base batch.
        sys_small = write_mixed_npy_system(
            self.tmpdir / "mixed_incompat_small",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": [7.0],
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        coord_4 = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0]
        sys_large = write_mixed_npy_system(
            self.tmpdir / "mixed_incompat_large",
            [
                {
                    "coord": [coord_4 for _ in range(10)],
                    "real_atom_types": np.tile([0, 0, 0, 1], (10, 1)).astype(np.int32),
                    "energy": None,
                },
                {
                    "coord": [coord_4 for _ in range(10)],
                    "real_atom_types": np.tile([0, 0, 0, 1], (10, 1)).astype(np.int32),
                    "energy": [17.0] * 10,
                },
                {
                    "coord": [coord_4 for _ in range(10)],
                    "real_atom_types": np.tile([0, 0, 0, 1], (10, 1)).astype(np.int32),
                    "energy": None,
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0, 0, 0],
        )
        data = DeepmdDataSystem(
            [str(sys_small), str(sys_large)],
            batch_size="mixed:1",
            test_size=1,
            type_map=["C", "O"],
            sys_probs=[1.0, 0.0],
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)

        orig_get_frame_batch = data.get_stat_frame_batch
        refs_by_sys: dict[int, list[weakref.ReferenceType[np.ndarray]]] = {}
        peak_live_by_sys: dict[int, int] = {}

        def _tracked_get_stat_frame_batch(sys_idx: int, token: tuple[int, int]) -> dict:
            gc.collect()
            sys_refs = refs_by_sys.setdefault(sys_idx, [])
            peak_live_by_sys[sys_idx] = max(
                peak_live_by_sys.get(sys_idx, 0),
                sum(ref() is not None for ref in sys_refs),
            )
            batch = orig_get_frame_batch(sys_idx, token)
            sys_refs.append(weakref.ref(batch["coord"]))
            return batch

        data.get_stat_frame_batch = _tracked_get_stat_frame_batch  # type: ignore[method-assign]
        sampled = make_stat_input(data, nbatches=1)

        # Coverage runs once for the shared mixed:1 pool rather than once per
        # statistical system, avoiding redundant decodes and duplicate inserts.
        self.assertEqual(set(refs_by_sys.keys()), {0})
        self.assertEqual(len(refs_by_sys[0]), 30)
        self.assertLessEqual(peak_live_by_sys[0], 1)
        large_fallbacks = [s for s in sampled if s["atype"].shape[1] == 4]
        self.assertEqual(len(large_fallbacks), 1)
        self.assertTrue(bool(large_fallbacks[0]["find_energy"]))
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_real_npy_mixed_reversed_order_uses_real_composition(self) -> None:
        """O-O first then C-C under mixed:1 must keep real per-frame counts."""
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "npy_reversed_oo_cc",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[1, 1]], dtype=np.int32),
                    "energy": [13.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": [7.0],
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        for batch_size in (1, "mixed:1"):
            with self.subTest(batch_size=batch_size):
                data = DeepmdDataSystem(
                    [str(sys_dir)],
                    batch_size=batch_size,
                    test_size=1,
                    type_map=["C", "O"],
                )
                data.add("energy", 1, atomic=False, must=False, high_prec=True)

                sampled = make_stat_input(data, nbatches=1)
                _assert_counts_match_types(sampled, ntypes=2)
                self.assertEqual(
                    collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                )
                bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

                data_tf = DeepmdDataSystem(
                    [str(sys_dir)],
                    batch_size=batch_size,
                    test_size=1,
                    type_map=["C", "O"],
                )
                data_tf.add("energy", 1, atomic=False, must=False, high_prec=True)
                all_stat = collect_batches(data_tf, nbatches=1, merge_sys=False)
                packed = _pack_collected_batches(all_stat)
                _assert_counts_match_types(packed, ntypes=2)
                tf_bias, _ = compute_output_stats(packed, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(tf_bias["energy"].ravel(), [3.5, 6.5])

    def test_real_npy_prioritizes_energy_over_forces_only_in_both_orders(self) -> None:
        """Forces-only candidates must not shadow energy-bearing ones in any order."""
        force_zero = [[0.1, 0.0, 0.0, -0.1, 0.0, 0.0]]
        co_force_only = {
            "coord": [[0.0, 0.0, 0.0, 2.5, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 1]], dtype=np.int32),
            "energy": None,
            "force": force_zero,
        }
        co_energy_only = {
            "coord": [[0.0, 0.0, 0.0, 2.6, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 1]], dtype=np.int32),
            "energy": [10.0],
            "force": None,
        }
        cc_both = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [7.0],
            "force": force_zero,
        }
        for order_name, candidates in (
            ("forces_first", [co_force_only, co_energy_only]),
            ("energy_first", [co_energy_only, co_force_only]),
        ):
            with self.subTest(order=order_name):
                sys_dir = write_mixed_npy_system(
                    self.tmpdir / f"npy_{order_name}",
                    [cc_both, *candidates],
                    type_map=["C", "O"],
                )
                data = DeepmdDataSystem(
                    [str(sys_dir)],
                    batch_size=1,
                    test_size=1,
                    type_map=["C", "O"],
                )
                data.add("energy", 1, atomic=False, must=False, high_prec=True)
                data.add("force", 3, atomic=True, must=False, high_prec=False)

                sampled = make_stat_input(data, nbatches=1)
                self.assertEqual(
                    collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                )
                bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

                data_tf = DeepmdDataSystem(
                    [str(sys_dir)],
                    batch_size=1,
                    test_size=1,
                    type_map=["C", "O"],
                )
                data_tf.add("energy", 1, atomic=False, must=False, high_prec=True)
                data_tf.add("force", 3, atomic=True, must=False, high_prec=False)
                all_stat = collect_batches(data_tf, nbatches=1, merge_sys=False)
                packed = _pack_collected_batches(all_stat)
                tf_bias, _ = compute_output_stats(packed, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(tf_bias["energy"].ravel(), [3.5, 6.5])

        # Also verify a compatible forces-only candidate does not preempt an
        # incompatible energy-bearing candidate when the base sample is forces-only.
        cc_force_only = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": None,
            "force": force_zero,
        }
        sys_compat_force = write_mixed_npy_system(
            self.tmpdir / "npy_compat_force_base",
            [cc_force_only, co_force_only, co_energy_only],
            type_map=["C", "O"],
        )
        data = DeepmdDataSystem(
            [str(sys_compat_force)], batch_size=1, test_size=1, type_map=["C", "O"]
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        data.add("force", 3, atomic=True, must=False, high_prec=False)
        sampled = make_stat_input(data, nbatches=1)
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [5.0, 5.0])

    def test_mixed_pool_checks_coverage_once_across_32_systems(self) -> None:
        """31 two-atom + 1 four-atom (16 rare frames) pool scans once and deduplicates."""
        sys_paths: list[str] = []
        for idx in range(31):
            sys_path = write_mixed_npy_system(
                self.tmpdir / f"pool_small_{idx:02d}",
                [
                    {
                        "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                        "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                        "energy": [7.0],
                    },
                ],
                type_map=["C", "O"],
                type_raw=[0, 0],
            )
            sys_paths.append(str(sys_path))

        coord_4 = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0]
        sys_large = write_mixed_npy_system(
            self.tmpdir / "pool_large",
            [
                {
                    "coord": [coord_4 for _ in range(16)],
                    "real_atom_types": np.tile([0, 0, 0, 1], (16, 1)).astype(np.int32),
                    "energy": [17.0] * 16,
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0, 0, 0],
        )
        sys_paths.append(str(sys_large))
        sys_probs = [1.0 / 31.0] * 31 + [0.0]

        for entry_name in ("make_stat_input", "collect_batches"):
            with self.subTest(entry=entry_name):
                data = DeepmdDataSystem(
                    sys_paths,
                    batch_size="mixed:1",
                    test_size=1,
                    type_map=["C", "O"],
                    sys_probs=sys_probs,
                )
                data.add("energy", 1, atomic=False, must=False, high_prec=True)

                source_scans = 0
                for child in data.data_systems:
                    orig_cov = child.get_mixed_type_coverage

                    def _count_cov(fn=orig_cov):
                        nonlocal source_scans
                        source_scans += 1
                        return fn()

                    child.get_mixed_type_coverage = _count_cov  # type: ignore[method-assign]

                orig_frame_batch = data.get_stat_frame_batch
                coord_refs: list[weakref.ReferenceType[np.ndarray]] = []
                peak_live = 0

                def _count_decode(
                    sys_idx: int,
                    token: tuple[int, int],
                    fn=orig_frame_batch,
                ) -> dict:
                    nonlocal peak_live
                    gc.collect()
                    peak_live = max(
                        peak_live, sum(ref() is not None for ref in coord_refs)
                    )
                    batch = fn(sys_idx, token)
                    coord_refs.append(weakref.ref(batch["coord"]))
                    return batch

                data.get_stat_frame_batch = _count_decode  # type: ignore[method-assign]

                if entry_name == "make_stat_input":
                    sampled = make_stat_input(data, nbatches=1)
                else:
                    all_stat = collect_batches(data, nbatches=1, merge_sys=False)
                    sampled = _pack_collected_batches(all_stat)

                # 32 initial draws keep their original budget and separate layouts,
                # plus exactly 1 deduplicated 4-atom supplement.
                self.assertEqual(source_scans, 32)
                self.assertEqual(len(coord_refs), 16)
                self.assertLessEqual(peak_live, 1)
                self.assertEqual(len(sampled), 33)
                self.assertEqual(
                    sum(1 for s in sampled if s["atype"].shape[1] == 2), 32
                )
                self.assertEqual(sum(1 for s in sampled if s["atype"].shape[1] == 4), 1)
                _assert_counts_match_types(sampled, ntypes=2)
                bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_single_frame_and_single_batch_share_bounds_validation(self) -> None:
        """Both single-frame loaders share bounds checking and frame lookup."""
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "single_lookup",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [10.0],
                },
            ],
            type_map=["C", "O"],
        )
        ds = DeepmdData(str(sys_dir), type_map=["C", "O"])
        ds.add("energy", 1, atomic=False, must=False, high_prec=True)
        for bad_idx in (-1, 1):
            with self.assertRaises(IndexError):
                ds.get_single_frame(bad_idx, 1)
            with self.assertRaises(IndexError):
                ds.get_single_batch(bad_idx)
        frame = ds.get_single_frame(0, 1)
        batch = ds.get_single_batch(0)
        np.testing.assert_array_equal(batch["type"].reshape(-1), frame["type"])
        np.testing.assert_array_equal(
            batch["real_natoms_vec"].reshape(-1), frame["real_natoms_vec"]
        )

    def test_real_npy_nbatches2_counts_bias_label_coverage_per_batch_in_both_orders(
        self,
    ) -> None:
        """nbatches=2 counts bias-label coverage per batch in both sample orders."""
        cc_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [7.0],
        }
        oo_unlabeled = {
            "coord": [[0.0, 0.0, 0.0, 2.2, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": None,
        }
        oo_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.4, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": [13.0],
        }
        for order_name, first_two in (
            ("labeled_first", [cc_labeled, oo_unlabeled]),
            ("unlabeled_first", [oo_unlabeled, cc_labeled]),
        ):
            sys_dir = write_mixed_npy_system(
                self.tmpdir / f"npy_nb2_{order_name}",
                [*first_two, oo_labeled],
                type_map=["C", "O"],
                type_raw=[0, 0],
            )
            for batch_size in (1, "mixed:1"):
                for entry_name in ("make_stat_input", "collect_batches"):
                    with self.subTest(
                        order=order_name,
                        batch_size=batch_size,
                        entry=entry_name,
                    ):
                        data = DeepmdDataSystem(
                            [str(sys_dir)],
                            batch_size=batch_size,
                            test_size=1,
                            type_map=["C", "O"],
                        )
                        data.add("energy", 1, atomic=False, must=False, high_prec=True)

                        source_scans = 0
                        orig_cov = data.data_systems[0].get_mixed_type_coverage

                        def _count_cov(fn=orig_cov):
                            nonlocal source_scans
                            source_scans += 1
                            return fn()

                        data.data_systems[0].get_mixed_type_coverage = _count_cov  # type: ignore[method-assign]

                        if entry_name == "make_stat_input":
                            sampled = make_stat_input(data, nbatches=2)
                        else:
                            all_stat = collect_batches(
                                data, nbatches=2, merge_sys=False
                            )
                            sampled = _pack_collected_batches(all_stat)

                        self.assertEqual(source_scans, 1)
                        _assert_counts_match_types(sampled, ntypes=2)
                        self.assertEqual(
                            collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                        )
                        bias, _ = compute_output_stats(
                            sampled, ntypes=2, keys=["energy"]
                        )
                        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_mixed_pool_nbatches2_scans_once_and_counts_per_batch_labels(
        self,
    ) -> None:
        """Multi-system mixed:1 pool with nbatches=2 scans once and fits both types."""
        cc_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [7.0],
        }
        oo_unlabeled = {
            "coord": [[0.0, 0.0, 0.0, 2.2, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": None,
        }
        sys_oo_labeled = write_mixed_npy_system(
            self.tmpdir / "pool_nb2_oo_labeled",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.4, 0.0, 0.0]],
                    "real_atom_types": np.array([[1, 1]], dtype=np.int32),
                    "energy": [13.0],
                }
            ],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        for order_name, sets in (
            ("labeled_first", [cc_labeled, oo_unlabeled]),
            ("unlabeled_first", [oo_unlabeled, cc_labeled]),
        ):
            sys_sampled = write_mixed_npy_system(
                self.tmpdir / f"pool_nb2_sampled_{order_name}",
                sets,
                type_map=["C", "O"],
                type_raw=[0, 0],
            )
            for entry_name in ("make_stat_input", "collect_batches"):
                with self.subTest(order=order_name, entry=entry_name):
                    data = DeepmdDataSystem(
                        [str(sys_sampled), str(sys_oo_labeled)],
                        batch_size="mixed:1",
                        test_size=1,
                        type_map=["C", "O"],
                        sys_probs=[1.0, 0.0],
                    )
                    data.add("energy", 1, atomic=False, must=False, high_prec=True)

                    source_scans = 0
                    for child in data.data_systems:
                        orig_cov = child.get_mixed_type_coverage

                        def _count_cov(fn=orig_cov):
                            nonlocal source_scans
                            source_scans += 1
                            return fn()

                        child.get_mixed_type_coverage = _count_cov  # type: ignore[method-assign]

                    if entry_name == "make_stat_input":
                        sampled = make_stat_input(data, nbatches=2)
                    else:
                        all_stat = collect_batches(data, nbatches=2, merge_sys=False)
                        sampled = _pack_collected_batches(all_stat)

                    # Two child systems in one shared pool -> scanned once each.
                    self.assertEqual(source_scans, 2)
                    _assert_counts_match_types(sampled, ntypes=2)
                    self.assertEqual(
                        collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                    )
                    bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                    np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_mixed2_preserves_per_frame_label_availability_in_both_orders(self) -> None:
        """Public mixed:2 keeps per-frame find_* masks intact in both draw orders."""
        cc_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [7.0],
        }
        oo_unlabeled = {
            "coord": [[0.0, 0.0, 0.0, 2.2, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": None,
        }
        oo_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.4, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": [13.0],
        }
        for order_name, first_two, cc_frame_idx in (
            ("labeled_first", [cc_labeled, oo_unlabeled], 0),
            ("unlabeled_first", [oo_unlabeled, cc_labeled], 1),
        ):
            sys_dir = write_mixed_npy_system(
                self.tmpdir / f"npy_mixed2_{order_name}",
                [*first_two, oo_labeled],
                type_map=["C", "O"],
                type_raw=[0, 0],
            )
            for entry_name in (
                "make_stat_input",
                "collect_batches",
                "grouped_make_stat_input",
            ):
                with self.subTest(order=order_name, entry=entry_name):
                    data = DeepmdDataSystem(
                        [str(sys_dir)],
                        batch_size="mixed:2",
                        test_size=1,
                        type_map=["C", "O"],
                    )
                    data.add("energy", 1, atomic=False, must=False, high_prec=True)

                    source_scans = 0
                    orig_cov = data.data_systems[0].get_mixed_type_coverage

                    def _count_cov(fn=orig_cov):
                        nonlocal source_scans
                        source_scans += 1
                        return fn()

                    data.data_systems[0].get_mixed_type_coverage = _count_cov  # type: ignore[method-assign]

                    loaded_tokens: list[tuple[int, int]] = []
                    orig_frame_batch = data.get_stat_frame_batch

                    def _record_token(
                        sys_idx: int,
                        token: tuple[int, int],
                        fn=orig_frame_batch,
                        tokens=loaded_tokens,
                    ) -> dict:
                        tokens.append(token)
                        return fn(sys_idx, token)

                    data.get_stat_frame_batch = _record_token  # type: ignore[method-assign]

                    if entry_name == "make_stat_input":
                        sampled = make_stat_input(data, nbatches=1)
                    elif entry_name == "collect_batches":
                        all_stat = collect_batches(data, nbatches=1, merge_sys=False)
                        sampled = _pack_collected_batches(all_stat)
                    else:
                        grouped = GroupedDataSystem([data], [1.0])
                        sampled = make_stat_input(grouped, nbatches=1)

                    # The labeled C-C draw must be preserved in both orders so
                    # supplementation only searches for the missing O-O energy.
                    self.assertEqual(source_scans, 1)
                    self.assertNotIn((0, cc_frame_idx), loaded_tokens)
                    self.assertIn((0, 2), loaded_tokens)
                    _assert_counts_match_types(sampled, ntypes=2)
                    self.assertEqual(
                        collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                    )
                    bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                    np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

        # Homogeneous mixed:2 draws still merge into a single 2-frame batch.
        homog_dir = write_mixed_npy_system(
            self.tmpdir / "npy_mixed2_homogeneous",
            [cc_labeled, oo_labeled],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        homog_data = DeepmdDataSystem(
            [str(homog_dir)],
            batch_size="mixed:2",
            test_size=1,
            type_map=["C", "O"],
        )
        homog_data.add("energy", 1, atomic=False, must=False, high_prec=True)
        homog_batches = homog_data.get_stat_batches(0)
        self.assertEqual(len(homog_batches), 1)
        self.assertEqual(homog_batches[0]["energy"].shape[0], 2)
        self.assertEqual(float(homog_batches[0]["find_energy"]), 1.0)

    def test_mixed2_multi_system_pool_and_pair_filter_preserve_labels(self) -> None:
        """Multi-system mixed:2 pool and pair filtering preserve per-frame masks."""
        cc_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [7.0],
        }
        oo_unlabeled = {
            "coord": [[0.0, 0.0, 0.0, 2.2, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": None,
        }
        sys_oo_labeled = write_mixed_npy_system(
            self.tmpdir / "pool_mixed2_oo_labeled",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.4, 0.0, 0.0]],
                    "real_atom_types": np.array([[1, 1]], dtype=np.int32),
                    "energy": [13.0],
                }
            ],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        for order_name, sets in (
            ("labeled_first", [cc_labeled, oo_unlabeled]),
            ("unlabeled_first", [oo_unlabeled, cc_labeled]),
        ):
            sys_sampled = write_mixed_npy_system(
                self.tmpdir / f"pool_mixed2_sampled_{order_name}",
                sets,
                type_map=["C", "O"],
                type_raw=[0, 0],
            )
            for entry_name in ("make_stat_input", "collect_batches"):
                with self.subTest(order=order_name, entry=entry_name):
                    data = DeepmdDataSystem(
                        [str(sys_sampled), str(sys_oo_labeled)],
                        batch_size="mixed:2",
                        test_size=1,
                        type_map=["C", "O"],
                        sys_probs=[1.0, 0.0],
                    )
                    data.add("energy", 1, atomic=False, must=False, high_prec=True)

                    source_scans = 0
                    for child in data.data_systems:
                        orig_cov = child.get_mixed_type_coverage

                        def _count_cov(fn=orig_cov):
                            nonlocal source_scans
                            source_scans += 1
                            return fn()

                        child.get_mixed_type_coverage = _count_cov  # type: ignore[method-assign]

                    if entry_name == "make_stat_input":
                        sampled = make_stat_input(data, nbatches=1)
                    else:
                        all_stat = collect_batches(data, nbatches=1, merge_sys=False)
                        sampled = _pack_collected_batches(all_stat)

                    # Two child systems in one shared pool -> scanned once each.
                    self.assertEqual(source_scans, 2)
                    _assert_counts_match_types(sampled, ntypes=2)
                    self.assertEqual(
                        collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                    )
                    bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                    np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

        # With pair filtering active, dropping one close-pair frame inside a
        # mixed:2 draw still counts the draw properly and supplements cleanly.
        cc_too_close = {
            "coord": [[0.0, 0.0, 0.0, 0.2, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [999.0],
        }
        sys_filtered = write_mixed_npy_system(
            self.tmpdir / "npy_mixed2_pair_filter",
            [
                cc_too_close,
                oo_unlabeled,
                cc_labeled,
                {
                    "coord": [[0.0, 0.0, 0.0, 2.4, 0.0, 0.0]],
                    "real_atom_types": np.array([[1, 1]], dtype=np.int32),
                    "energy": [13.0],
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        filtered_data = DeepmdDataSystem(
            [str(sys_filtered)],
            batch_size="mixed:2",
            test_size=1,
            type_map=["C", "O"],
        )
        req = min_pair_dist_requirement(1.0)
        assert req is not None
        filtered_data.add_data_requirements(
            [
                DataRequirementItem(
                    "energy", 1, atomic=False, must=False, high_prec=True
                ),
                req,
            ]
        )
        sampled = make_stat_input(filtered_data, nbatches=1, min_pair_dist=1.0)
        _assert_counts_match_types(sampled, ntypes=2)
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].ravel(), [3.5, 6.5])

    def test_append_missing_type_frames_for_pool_counts_multi_batch_entry_per_batch(
        self,
    ) -> None:
        """Direct multi-batch sys_stat entry counts each batch's own label mask."""
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "direct_multi_batch_entry",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 0]], dtype=np.int32),
                    "energy": [7.0],
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.2, 0.0, 0.0]],
                    "real_atom_types": np.array([[1, 1]], dtype=np.int32),
                    "energy": None,
                },
                {
                    "coord": [[0.0, 0.0, 0.0, 2.4, 0.0, 0.0]],
                    "real_atom_types": np.array([[1, 1]], dtype=np.int32),
                    "energy": [13.0],
                },
            ],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        data = DeepmdDataSystem(
            [str(sys_dir)], batch_size=1, test_size=1, type_map=["C", "O"]
        )
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        b_cc = data.get_stat_frame_batch(0, (0, 0))
        b_oo_unlabeled = data.get_stat_frame_batch(0, (0, 1))

        for order_name, pair in (
            ("labeled_first", [b_cc, b_oo_unlabeled]),
            ("unlabeled_first", [b_oo_unlabeled, b_cc]),
        ):
            with self.subTest(order=order_name):
                stacked = {key: [b[key] for b in pair] for key in pair[0]}
                extras = _append_missing_type_frames_for_pool(
                    data, [(0, stacked)], normalized=False
                )
                # The stacked entry mixes labeled and unlabeled batches, so
                # coverage must detect that O lacks energy and return the
                # labeled O-O frame as a separate batch without mutating it.
                self.assertEqual(len(extras), 1)
                self.assertEqual(len(stacked["real_natoms_vec"]), 2)
                self.assertTrue(bool(float(extras[0]["find_energy"]) > 0.5))
                np.testing.assert_allclose(extras[0]["energy"], [[13.0]])
                np.testing.assert_array_equal(
                    extras[0]["real_natoms_vec"][:, 2:], [[0, 2]]
                )

    def test_shared_batch_grouping_and_coverage_helpers(self) -> None:
        """Shared grouping and per-label coverage helpers stay aligned across policies."""
        base = {
            "coord": np.zeros((1, 6), dtype=np.float64),
            "box": np.zeros((1, 9), dtype=np.float64),
            "natoms_vec": np.array([2, 2, 2, 0], dtype=np.int32),
            "real_natoms_vec": np.array([[2, 2, 2, 0]], dtype=np.int32),
            "energy": np.array([[7.0]], dtype=np.float64),
            "find_energy": np.float32(1.0),
            "find_force": np.float32(1.0),
            "find_pair_margin": np.float32(1.0),
        }
        same_bucket = {
            "coord": np.ones((2, 6), dtype=np.float64),
            "box": np.ones((2, 9), dtype=np.float64),
            "natoms_vec": np.array([2, 2, 1, 1], dtype=np.int32),
            "real_natoms_vec": np.array([[2, 2, 1, 1], [2, 2, 1, 1]], dtype=np.int32),
            "energy": np.array([[10.0], [10.0]], dtype=np.float64),
            "find_energy": np.float32(1.0),
            "find_force": np.float32(1.0),
            "find_pair_margin": np.float32(0.0),
        }
        unlabeled = {
            **base,
            "real_natoms_vec": np.array([[2, 2, 0, 2]], dtype=np.int32),
            "energy": np.array([[0.0]], dtype=np.float64),
            "find_energy": np.float32(0.0),
        }
        non_pbc = {**base, "box": None}
        extra_key = {**base, "fparam": np.zeros((1, 1), dtype=np.float64)}
        wider_1d = {**base, "natoms_vec": np.array([2, 2, 2, 0, 0], dtype=np.int32)}

        groups = group_compatible_batches(
            [base, same_bucket, unlabeled, non_pbc, extra_key, wider_1d]
        )
        # base + same_bucket share exact keys, trailing shapes, 1-D natoms_vec
        # shape, and non-filter find_* flags; each remaining variant splits out.
        self.assertEqual([len(g) for g in groups], [2, 1, 1, 1, 1])

        # With min_concat_ndim=1 (PyTorch's 1-D frame-leading tensor policy),
        # differing 1-D lengths are concatenable along axis 0.
        self.assertFalse(
            batches_are_compatible(base, wider_1d, exact_keys=True, min_concat_ndim=2)
        )
        self.assertTrue(
            batches_are_compatible(base, wider_1d, exact_keys=True, min_concat_ndim=1)
        )

        # Per-batch coverage accounting treats labeled and unlabeled draws
        # identically regardless of order and ignores non-bias find_* flags.
        for pair in ([base, unlabeled], [unlabeled, base]):
            target_keys, sampled_counts, label_counts = accumulate_sampled_coverage(
                pair
            )
            self.assertEqual(target_keys, ("energy",))
            np.testing.assert_array_equal(sampled_counts, [2, 2])
            np.testing.assert_array_equal(label_counts["energy"], [2, 0])

        # Shared supplementation skips the dataset scan when all possible types
        # already have both observed and active-label coverage.
        scans = 0

        def _count_scan():
            nonlocal scans
            scans += 1
            return np.array([4, 2], dtype=np.int64), [[0], [1]]

        covered_entry = {key: [base[key], same_bucket[key]] for key in base}
        extras = supplement_missing_type_entries(
            [covered_entry],
            get_possible_types=lambda: np.array([0, 1], dtype=np.int64),
            get_type_coverage=_count_scan,
            load_candidate=lambda _tok: None,
            append_to_entry=lambda target, batch: [
                target[k].append(batch[k]) for k in target
            ],
        )
        self.assertEqual(extras, [])
        self.assertEqual(scans, 0)

        # Shared pre-merge frame partitioning preserves first-seen order and
        # separates differing keys, None values, mesh shapes, and all find_*
        # flags (including find_pair_margin).
        f_base = {
            "coord": np.zeros((1, 6)),
            "box": np.zeros((1, 9)),
            "default_mesh": np.zeros((6,), dtype=np.int32),
            "find_energy": np.float32(1.0),
            "find_pair_margin": np.float32(1.0),
        }
        f_same = {**f_base, "coord": np.ones((1, 6))}
        f_unlabeled = {**f_base, "find_energy": np.float32(0.0)}
        f_no_margin = {**f_base, "find_pair_margin": np.float32(0.0)}
        f_non_pbc = {**f_base, "box": None}
        f_diff_mesh = {**f_base, "default_mesh": np.zeros((7,), dtype=np.int32)}
        self.assertEqual(frame_label_signature(f_base), frame_label_signature(f_same))
        self.assertNotEqual(
            frame_label_signature(f_base), frame_label_signature(f_no_margin)
        )
        parts = partition_frames_by_label_availability(
            [f_base, f_unlabeled, f_same, f_no_margin, f_non_pbc, f_diff_mesh]
        )
        self.assertEqual([len(part) for part in parts], [2, 1, 1, 1, 1])

    def test_unsupported_mixed_source_logs_warning(self) -> None:
        """Sources without coverage hooks warn instead of skipping silently."""
        with self.assertLogs("deepmd.utils.model_stat", level="WARNING"):
            sampled = make_stat_input(_UnsupportedMixedData(), nbatches=1)
        self.assertEqual(len(sampled), 1)


if __name__ == "__main__":
    unittest.main()
