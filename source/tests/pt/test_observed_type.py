# SPDX-License-Identifier: LGPL-3.0-or-later
import json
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
import torch

from deepmd.pt.utils.dataloader import (
    DpLoaderSet,
    collate_batch,
)
from deepmd.pt.utils.dataset import (
    DeepmdDataSetForLoader,
)
from deepmd.pt.utils.dataset import collate_batch as dataset_collate_batch
from deepmd.pt.utils.dataset import (
    collate_stat_batches,
)
from deepmd.pt.utils.lmdb_dataset import (
    LmdbDataset,
)
from deepmd.pt.utils.stat import (
    _append_missing_type_frames,
    _restore_observed_type_from_file,
    _save_observed_type_to_file,
    collect_observed_types,
    compute_output_stats,
    make_stat_input,
    scan_redu_stats,
)
from deepmd.utils.data import (
    DataRequirementItem,
    min_pair_dist_requirement,
)
from deepmd.utils.data_group import (
    GroupedDataset,
)
from deepmd.utils.path import (
    DPPath,
)

from ..common.mixed_type_data import (
    create_mixed_type_lmdb,
    write_mixed_npy_system,
)


class TestCollectObservedTypes(unittest.TestCase):
    """Test collect_observed_types with mock sampled data."""

    def test_single_system(self) -> None:
        sampled = [
            {"atype": torch.tensor([[0, 1, 0, 1]], device="cpu")},
        ]
        type_map = ["O", "H", "Au"]
        result = collect_observed_types(sampled, type_map)
        self.assertEqual(result, ["H", "O"])

    def test_multiple_systems(self) -> None:
        sampled = [
            {"atype": torch.tensor([[0, 0, 0]], device="cpu")},
            {"atype": torch.tensor([[1, 1, 2]], device="cpu")},
        ]
        type_map = ["O", "H", "Au"]
        result = collect_observed_types(sampled, type_map)
        self.assertEqual(result, ["H", "O", "Au"])

    def test_subset_of_types(self) -> None:
        sampled = [
            {"atype": torch.tensor([[2, 2]], device="cpu")},
        ]
        type_map = ["O", "H", "Au"]
        result = collect_observed_types(sampled, type_map)
        self.assertEqual(result, ["Au"])

    def test_multi_frame(self) -> None:
        sampled = [
            {"atype": torch.tensor([[0, 1], [0, 0]], device="cpu")},
        ]
        type_map = ["O", "H"]
        result = collect_observed_types(sampled, type_map)
        self.assertEqual(result, ["H", "O"])

    def test_out_of_range_index_ignored(self) -> None:
        sampled = [
            {"atype": torch.tensor([[0, 5]], device="cpu")},
        ]
        type_map = ["O", "H"]
        result = collect_observed_types(sampled, type_map)
        self.assertEqual(result, ["O"])


class _FakeMixedDataset:
    """Minimal PyTorch dataset wrapper exposing stat coverage hooks."""

    def __init__(self, min_pair_distances: tuple[float, ...] = (1.0, 1.0, 1.0)) -> None:
        self.min_pair_distances = min_pair_distances

    def __getitem__(self, index: int) -> dict:
        """Return the representative frame containing the missing type."""
        atom_type = 0 if index == 0 else 1
        return {
            "coord": np.full((6,), index, dtype=np.float32),
            "atype": np.array([atom_type, -1], dtype=np.int32),
            "box": np.eye(3, dtype=np.float32).reshape(-1),
            "real_natoms_vec": np.array(
                [2, 2, int(atom_type == 0), int(atom_type == 1)], dtype=np.int32
            ),
            "pair_margin": np.array(
                [self.min_pair_distances[index] / 0.5], dtype=np.float64
            ),
            "find_pair_margin": np.float32(1.0),
        }

    def get_stat_type_coverage(
        self, dataloader: object = None
    ) -> tuple[np.ndarray, list[list[int]]]:
        """Return per-type counts and candidate frame indices."""
        del dataloader
        return np.array([1, 2], dtype=np.int64), [[0], [1, 2]]

    def get_stat_frame_batch(self, token: int, dataloader: object = None) -> dict:
        """Collate one candidate frame on CPU."""
        del dataloader
        with torch.device("cpu"):
            return collate_batch([self[int(token)]])


class TestStatSamplingCoverage(unittest.TestCase):
    """Mixed-type statistics samples should cover all dataset types."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir)

    def test_make_stat_input_covers_later_valid_rare_type(self) -> None:
        """The public caller supplements its bounded sample after filtering."""
        dataset = _FakeMixedDataset((1.0, 0.1, 0.8))
        with torch.device("cpu"):
            # The one-batch budget initially observes only type 0. Type 1's
            # first representative is rejected; its later frame must survive
            # supplementation, concatenation, and final device conversion.
            dataloader = [collate_batch([dataset[index]]) for index in range(3)]
            for options in (
                {"min_pair_dist": 0.5},
                {"filter_enabled_by_system": [True]},
            ):
                with self.subTest(options=options):
                    sampled = make_stat_input(
                        [dataset], [dataloader], nbatches=1, **options
                    )
                    self.assertEqual(len(sampled), 1)
                    result = sampled[0]
                    torch.testing.assert_close(
                        result["atype"].cpu(),
                        torch.tensor([[0, -1], [1, -1]], dtype=torch.int32),
                    )
                    torch.testing.assert_close(
                        result["coord"].cpu(),
                        torch.stack([torch.zeros(6), torch.full((6,), 2.0)]),
                    )
                    self.assertTrue(torch.all(result["pair_margin"] >= 1.0))
                    self.assertTrue(
                        torch.all(result["real_natoms_vec"][:, 2:].sum(dim=0) > 0)
                    )

    def test_append_missing_mixed_type_frame(self) -> None:
        """Append a representative frame under an explicit CPU device."""
        with torch.device("cpu"):
            sys_stat = {
                "coord": [torch.zeros((1, 6), dtype=torch.float32)],
                "atype": [torch.tensor([[0, -1]], dtype=torch.int32)],
                "box": [torch.eye(3, dtype=torch.float32).reshape(1, 9)],
                "real_natoms_vec": [torch.tensor([[2, 2, 1, 0]], dtype=torch.int32)],
            }

            _append_missing_type_frames(sys_stat, _FakeMixedDataset())

            self.assertEqual(len(sys_stat["real_natoms_vec"]), 2)
            sampled_counts = torch.cat(sys_stat["real_natoms_vec"], dim=0)[:, 2:].sum(
                dim=0
            )
            self.assertTrue(torch.all(sampled_counts > 0))

    def test_append_missing_type_uses_later_valid_distance_frame(self) -> None:
        """Skip a too-close rare-type frame and append a later valid one."""
        with torch.device("cpu"):
            sys_stat = {
                "coord": [torch.zeros((1, 6), dtype=torch.float32)],
                "atype": [torch.tensor([[0, -1]], dtype=torch.int32)],
                "box": [torch.eye(3, dtype=torch.float32).reshape(1, 9)],
                "real_natoms_vec": [torch.tensor([[2, 2, 1, 0]], dtype=torch.int32)],
            }

            _append_missing_type_frames(
                sys_stat,
                _FakeMixedDataset((1.0, 0.1, 0.8)),
                filter_enabled=True,
            )

            self.assertEqual(len(sys_stat["real_natoms_vec"]), 2)
            torch.testing.assert_close(sys_stat["coord"][-1], torch.full((1, 6), 2.0))

    def test_append_missing_type_warns_when_all_frames_are_too_close(self) -> None:
        """Leave a type uncovered when no representative passes the threshold."""
        with torch.device("cpu"):
            sys_stat = {
                "coord": [torch.zeros((1, 6), dtype=torch.float32)],
                "atype": [torch.tensor([[0, -1]], dtype=torch.int32)],
                "box": [torch.eye(3, dtype=torch.float32).reshape(1, 9)],
                "real_natoms_vec": [torch.tensor([[2, 2, 1, 0]], dtype=torch.int32)],
            }

            with self.assertLogs("deepmd.pt.utils.stat", level="WARNING"):
                _append_missing_type_frames(
                    sys_stat,
                    _FakeMixedDataset((1.0, 0.1, 0.2)),
                    filter_enabled=True,
                )

            self.assertEqual(len(sys_stat["real_natoms_vec"]), 1)

    def test_real_npy_label_availability_preserved_in_pt_bias_fit(self) -> None:
        """Preserve find_energy through PT supplementation without corrupting bias."""
        energy_req = [
            DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True)
        ]

        # Case 1: energy 7 only on C-C; rare C-O is unlabeled.
        sys_labeled_cc = write_mixed_npy_system(
            self.tmpdir / "pt_labeled_cc",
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
        loader = DpLoaderSet(
            [str(sys_labeled_cc)], batch_size=1, type_map=["C", "O"], shuffle=False
        )
        loader.add_data_requirement(energy_req)
        sampled = make_stat_input(loader.systems, loader.dataloaders, nbatches=1)
        self.assertEqual(len(sampled), 2)
        self.assertEqual(float(sampled[0]["find_energy"]), 1.0)
        self.assertEqual(float(sampled[1]["find_energy"]), 0.0)
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 0.0])

        # Case 2: energy 7 only on rare C-O; C-C is unlabeled (placeholder 0).
        sys_labeled_co = write_mixed_npy_system(
            self.tmpdir / "pt_labeled_co",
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
        loader = DpLoaderSet(
            [str(sys_labeled_co)], batch_size=1, type_map=["C", "O"], shuffle=False
        )
        loader.add_data_requirement(energy_req)
        sampled = make_stat_input(loader.systems, loader.dataloaders, nbatches=1)
        self.assertEqual(len(sampled), 2)
        self.assertEqual(float(sampled[0]["find_energy"]), 0.0)
        self.assertEqual(float(sampled[1]["find_energy"]), 1.0)
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 3.5])

        # Case 3: unlabeled C-O followed by labeled C-O -> prefer labeled C-O.
        sys_later_labeled = write_mixed_npy_system(
            self.tmpdir / "pt_later_labeled",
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
        loader = DpLoaderSet(
            [str(sys_later_labeled)], batch_size=1, type_map=["C", "O"], shuffle=False
        )
        loader.add_data_requirement(energy_req)
        sampled = make_stat_input(loader.systems, loader.dataloaders, nbatches=1)
        self.assertEqual(len(sampled), 1)
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 6.5])

    def test_real_npy_integral_float_atom_types_in_pt(self) -> None:
        """Integral float real_atom_types.npy works with PT type_map remapping."""
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "pt_float_types",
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
        loader = DpLoaderSet(
            [str(sys_dir)], batch_size=1, type_map=["C", "O"], shuffle=False
        )
        loader.add_data_requirement(
            [DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True)]
        )
        sampled = make_stat_input(loader.systems, loader.dataloaders, nbatches=1)
        self.assertEqual(len(sampled), 1)
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 6.5])

    def test_dataset_get_stat_frame_batch_without_dataloader_uses_collate_batch(
        self,
    ) -> None:
        """Dataset fallback collation shares collate_batch without cyclic imports."""
        self.assertIs(dataset_collate_batch, collate_batch)
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "pt_dataset_collate",
            [
                {
                    "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
                    "real_atom_types": np.array([[0, 1]], dtype=np.int32),
                    "energy": [10.0],
                },
            ],
            type_map=["C", "O"],
        )
        dataset = DeepmdDataSetForLoader(str(sys_dir), type_map=["C", "O"])
        dataset.add_data_requirement(
            [DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True)]
        )
        batch = dataset.get_stat_frame_batch(0, dataloader=None)
        self.assertEqual(tuple(batch["coord"].shape), (1, 2, 3))
        self.assertEqual(float(batch["find_energy"]), 1.0)

    def test_real_lmdb_and_grouped_pt_datasets_cover_rare_types(self) -> None:
        """PT LMDB and grouped NPY+LMDB datasets cover rare types with 1-batch budget."""
        lmdb_frames = [
            {
                "atom_types": [0, 0],
                "coord": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                "energy": 7.0,
            }
            for _ in range(10)
        ] + [
            {
                "atom_types": [0, 1],
                "coord": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
                "energy": 10.0,
            },
        ]
        lmdb_path = create_mixed_type_lmdb(
            self.tmpdir / "pt_rare.lmdb", lmdb_frames, type_map=["C", "O"]
        )
        lmdb_ds = LmdbDataset(str(lmdb_path), ["C", "O"], batch_size=1)
        lmdb_ds.add_data_requirement(
            [DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True)]
        )
        try:
            sampled = make_stat_input(lmdb_ds.systems, lmdb_ds.dataloaders, nbatches=1)
            self.assertEqual(len(sampled), 1)
            counts = sampled[0]["real_natoms_vec"][:, 2:].sum(dim=0).cpu().numpy()
            self.assertTrue(np.all(counts > 0))
            bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
            np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 6.5])
        finally:
            lmdb_ds.close()

        # Grouped NPY + LMDB dataset in PT.
        npy_dir = write_mixed_npy_system(
            self.tmpdir / "pt_grouped_npy",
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
        npy_loader = DpLoaderSet(
            [str(npy_dir)], batch_size=1, type_map=["C", "O"], shuffle=False
        )
        lmdb_child = LmdbDataset(str(lmdb_path), ["C", "O"], batch_size=1)
        grouped = GroupedDataset(
            [npy_loader, lmdb_child],
            [{"systems": [str(npy_dir)]}, {"systems": str(lmdb_path)}],
            [0.5, 0.5],
        )
        grouped.add_data_requirement(
            [DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True)]
        )
        try:
            sampled = make_stat_input(grouped.systems, grouped.dataloaders, nbatches=1)
            self.assertEqual(len(sampled), 2)
            for sys_sample in sampled:
                counts = sys_sample["real_natoms_vec"][:, 2:].sum(dim=0).cpu().numpy()
                self.assertTrue(np.all(counts > 0))
            bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
            np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 6.5])
        finally:
            grouped.close()

    def test_real_npy_pt_prioritizes_energy_over_forces_only_in_both_orders(
        self,
    ) -> None:
        """PT sampling prioritizes energy-bearing candidates over forces-only ones."""
        force_zero = [[0.1, 0.0, 0.0, -0.1, 0.0, 0.0]]
        cc_both = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [7.0],
            "force": force_zero,
        }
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
        reqs = [
            DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True),
            DataRequirementItem("force", 3, atomic=True, must=False, high_prec=False),
        ]
        for order_name, candidates in (
            ("forces_first", [co_force_only, co_energy_only]),
            ("energy_first", [co_energy_only, co_force_only]),
        ):
            with self.subTest(order=order_name):
                sys_dir = write_mixed_npy_system(
                    self.tmpdir / f"pt_{order_name}",
                    [cc_both, *candidates],
                    type_map=["C", "O"],
                )
                loader = DpLoaderSet(
                    [str(sys_dir)],
                    batch_size=1,
                    type_map=["C", "O"],
                    shuffle=False,
                )
                loader.add_data_requirement(reqs)
                sampled = make_stat_input(
                    loader.systems, loader.dataloaders, nbatches=1
                )
                self.assertEqual(
                    collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                )
                bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(
                    bias["energy"].cpu().numpy().ravel(), [3.5, 6.5]
                )

        # Also verify a compatible forces-only candidate does not preempt an
        # incompatible energy-bearing candidate when the base sample is forces-only.
        cc_force_only = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": None,
            "force": force_zero,
        }
        sys_compat_force = write_mixed_npy_system(
            self.tmpdir / "pt_compat_force_base",
            [cc_force_only, co_force_only, co_energy_only],
            type_map=["C", "O"],
        )
        loader = DpLoaderSet(
            [str(sys_compat_force)], batch_size=1, type_map=["C", "O"], shuffle=False
        )
        loader.add_data_requirement(reqs)
        sampled = make_stat_input(loader.systems, loader.dataloaders, nbatches=1)
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [5.0, 5.0])

    def test_real_npy_pt_nbatches2_counts_bias_label_coverage_per_batch_in_both_orders(
        self,
    ) -> None:
        """PT nbatches=2 preserves per-batch find_energy masks and fits both biases."""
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
        reqs = [
            DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True),
        ]
        for order_name, first_two in (
            ("labeled_first", [cc_labeled, oo_unlabeled]),
            ("unlabeled_first", [oo_unlabeled, cc_labeled]),
        ):
            with self.subTest(order=order_name):
                sys_dir = write_mixed_npy_system(
                    self.tmpdir / f"pt_nb2_{order_name}",
                    [*first_two, oo_labeled],
                    type_map=["C", "O"],
                    type_raw=[0, 0],
                )
                loader = DpLoaderSet(
                    [str(sys_dir)],
                    batch_size=1,
                    type_map=["C", "O"],
                    shuffle=False,
                )
                loader.add_data_requirement(reqs)

                source_scans = 0
                orig_cov = loader.systems[0].data_system.get_mixed_type_coverage

                def _count_cov(fn=orig_cov):
                    nonlocal source_scans
                    source_scans += 1
                    return fn()

                loader.systems[0].data_system.get_mixed_type_coverage = _count_cov  # type: ignore[method-assign]

                sampled = make_stat_input(
                    loader.systems, loader.dataloaders, nbatches=2
                )
                self.assertEqual(source_scans, 1)
                self.assertEqual(
                    collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                )
                bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                np.testing.assert_allclose(
                    bias["energy"].cpu().numpy().ravel(), [3.5, 6.5]
                )

    def test_pt_make_stat_input_shared_grouping_1d_tensors_and_exact_keys(
        self,
    ) -> None:
        """PT make_stat_input uses shared grouping for 1-D tensors and exact keys."""
        with torch.device("cpu"):
            batch_a = {
                "coord": torch.zeros((1, 6), dtype=torch.float32),
                "atype": torch.tensor([[0, 0]], dtype=torch.int32),
                "box": torch.eye(3, dtype=torch.float32).reshape(1, 9),
                "real_natoms_vec": torch.tensor([[2, 2, 2, 0]], dtype=torch.int32),
                "pair_margin": torch.tensor([2.0], dtype=torch.float64),
                "find_pair_margin": np.float32(1.0),
                "energy": torch.tensor([[7.0]], dtype=torch.float64),
                "find_energy": np.float32(1.0),
            }
            # Compatible 2-frame batch: 1-D pair_margin has length 2 != 1, so it
            # must still merge into the same bucket under min_concat_ndim=1.
            batch_b = {
                "coord": torch.ones((2, 6), dtype=torch.float32),
                "atype": torch.tensor([[0, 1], [1, 1]], dtype=torch.int32),
                "box": torch.eye(3, dtype=torch.float32).reshape(1, 9).repeat(2, 1),
                "real_natoms_vec": torch.tensor(
                    [[2, 2, 1, 1], [2, 2, 0, 2]], dtype=torch.int32
                ),
                "pair_margin": torch.tensor([2.5, 3.0], dtype=torch.float64),
                "find_pair_margin": np.float32(1.0),
                "energy": torch.tensor([[10.0], [13.0]], dtype=torch.float64),
                "find_energy": np.float32(1.0),
            }
            # Different key set (includes active fparam) must split into a second bucket.
            batch_c = {
                **batch_a,
                "fparam": torch.tensor([[1.0]], dtype=torch.float64),
                "find_fparam": np.float32(1.0),
            }
            sampled = make_stat_input(
                [object()],
                [[batch_a, batch_b, batch_c]],
                nbatches=3,
                min_pair_dist=0.5,
            )
            self.assertEqual(len(sampled), 2)
            self.assertEqual(tuple(sampled[0]["pair_margin"].shape), (3,))
            self.assertEqual(tuple(sampled[0]["coord"].shape), (3, 6))
            self.assertNotIn("fparam", sampled[0])
            self.assertEqual(tuple(sampled[1]["coord"].shape), (1, 6))
            self.assertIn("fparam", sampled[1])

    def test_real_npy_pt_batch_size2_preserves_per_frame_label_availability_in_both_orders(
        self,
    ) -> None:
        """Public PT NPY stats path partitions mixed-label batches before collation."""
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
        energy_req = [
            DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True),
        ]

        for order_name, first_two, cc_frame_idx in (
            ("labeled_first", [cc_labeled, oo_unlabeled], 0),
            ("unlabeled_first", [oo_unlabeled, cc_labeled], 1),
        ):
            sys_dir = write_mixed_npy_system(
                self.tmpdir / f"pt_bs2_{order_name}",
                [*first_two, oo_labeled],
                type_map=["C", "O"],
                type_raw=[0, 0],
            )
            for entry_name in ("dp_loader_set", "grouped_dataset"):
                with self.subTest(order=order_name, entry=entry_name):
                    loader = DpLoaderSet(
                        [str(sys_dir)],
                        batch_size=2,
                        type_map=["C", "O"],
                        shuffle=False,
                    )
                    if entry_name == "grouped_dataset":
                        source: DpLoaderSet | GroupedDataset = GroupedDataset(
                            [loader],
                            [{"systems": [str(sys_dir)]}],
                            [1.0],
                        )
                    else:
                        source = loader
                    source.add_data_requirement(energy_req)

                    source_scans = 0
                    orig_cov = loader.systems[0].data_system.get_mixed_type_coverage

                    def _count_cov(fn=orig_cov):
                        nonlocal source_scans
                        source_scans += 1
                        return fn()

                    loader.systems[0].data_system.get_mixed_type_coverage = _count_cov  # type: ignore[method-assign]

                    loaded_tokens: list[int] = []
                    orig_frame_batch = loader.systems[0].get_stat_frame_batch

                    def _record_token(
                        token: int,
                        dataloader: object = None,
                        fn=orig_frame_batch,
                        tokens=loaded_tokens,
                    ) -> dict:
                        tokens.append(int(token))
                        return fn(token, dataloader)

                    loader.systems[0].get_stat_frame_batch = _record_token  # type: ignore[method-assign]

                    sampled = make_stat_input(
                        source.systems, source.dataloaders, nbatches=1
                    )

                    # The labeled C-C frame must survive in both draw orders so
                    # supplementation only fetches the missing O-O energy frame.
                    self.assertEqual(source_scans, 1)
                    self.assertNotIn(cc_frame_idx, loaded_tokens)
                    self.assertIn(2, loaded_tokens)
                    self.assertEqual(
                        collect_observed_types(sampled, ["C", "O"]), ["C", "O"]
                    )
                    bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
                    np.testing.assert_allclose(
                        bias["energy"].cpu().numpy().ravel(), [3.5, 6.5]
                    )

                    # Normal training loader must remain completely unchanged.
                    self.assertIs(loader.dataloaders[0].collate_fn, collate_batch)
                    with torch.device("cpu"):
                        train_batch = next(iter(loader.dataloaders[0]))
                    self.assertEqual(train_batch["coord"].shape[0], 2)
                    self.assertEqual(
                        float(train_batch["find_energy"]),
                        1.0 if order_name == "labeled_first" else 0.0,
                    )

            # Full-pass reduced scan (data_stat_full) must also preserve
            # per-frame availability under batch_size=2 in both orders.
            with self.subTest(order=order_name, entry="scan_redu_stats"):
                full_loader = DpLoaderSet(
                    [str(sys_dir)],
                    batch_size=2,
                    type_map=["C", "O"],
                    shuffle=False,
                )
                full_loader.add_data_requirement(energy_req)
                scan_result = scan_redu_stats(
                    full_loader.dataloaders, ntypes=2, keys=["energy"]
                )
                self.assertEqual(scan_result.nframes, 3)
                bias, _ = scan_result.stats["energy"].solve()
                np.testing.assert_allclose(bias.ravel(), [3.5, 6.5])

        # Homogeneous batch_size=2 draws stay merged in a single 2-frame batch
        # without extra coverage scans.
        homog_dir = write_mixed_npy_system(
            self.tmpdir / "pt_bs2_homogeneous",
            [cc_labeled, oo_labeled],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        homog_loader = DpLoaderSet(
            [str(homog_dir)], batch_size=2, type_map=["C", "O"], shuffle=False
        )
        homog_loader.add_data_requirement(energy_req)
        homog_scans = 0
        orig_homog_cov = homog_loader.systems[0].data_system.get_mixed_type_coverage

        def _count_homog_cov(fn=orig_homog_cov):
            nonlocal homog_scans
            homog_scans += 1
            return fn()

        homog_loader.systems[0].data_system.get_mixed_type_coverage = _count_homog_cov  # type: ignore[method-assign]
        homog_sampled = make_stat_input(
            homog_loader.systems, homog_loader.dataloaders, nbatches=1
        )
        self.assertEqual(homog_scans, 0)
        self.assertEqual(len(homog_sampled), 1)
        self.assertEqual(homog_sampled[0]["coord"].shape[0], 2)
        bias, _ = compute_output_stats(homog_sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 6.5])

        # Full-system single draw (batch_size=3) partitions labeled frames away
        # from the leading unlabeled frame and fits both biases with zero scans.
        bs3_dir = write_mixed_npy_system(
            self.tmpdir / "pt_bs3_unlabeled_first",
            [oo_unlabeled, cc_labeled, oo_labeled],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        bs3_loader = DpLoaderSet(
            [str(bs3_dir)], batch_size=3, type_map=["C", "O"], shuffle=False
        )
        bs3_loader.add_data_requirement(energy_req)
        bs3_scans = 0
        orig_bs3_cov = bs3_loader.systems[0].data_system.get_mixed_type_coverage

        def _count_bs3_cov(fn=orig_bs3_cov):
            nonlocal bs3_scans
            bs3_scans += 1
            return fn()

        bs3_loader.systems[0].data_system.get_mixed_type_coverage = _count_bs3_cov  # type: ignore[method-assign]
        bs3_sampled = make_stat_input(
            bs3_loader.systems, bs3_loader.dataloaders, nbatches=1
        )
        self.assertEqual(bs3_scans, 0)
        self.assertEqual(len(bs3_sampled), 2)
        bias, _ = compute_output_stats(bs3_sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 6.5])

    def test_real_npy_pt_batch_size2_pair_filter_preserves_labels(self) -> None:
        """Pair filtering drops close-contact sub-batches while preserving valid labels."""
        cc_too_close = {
            "coord": [[0.0, 0.0, 0.0, 0.2, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [999.0],
        }
        oo_unlabeled = {
            "coord": [[0.0, 0.0, 0.0, 2.2, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": None,
        }
        cc_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
            "real_atom_types": np.array([[0, 0]], dtype=np.int32),
            "energy": [7.0],
        }
        oo_labeled = {
            "coord": [[0.0, 0.0, 0.0, 2.4, 0.0, 0.0]],
            "real_atom_types": np.array([[1, 1]], dtype=np.int32),
            "energy": [13.0],
        }
        sys_dir = write_mixed_npy_system(
            self.tmpdir / "pt_bs2_pair_filter",
            [cc_too_close, oo_unlabeled, cc_labeled, oo_labeled],
            type_map=["C", "O"],
            type_raw=[0, 0],
        )
        req = min_pair_dist_requirement(1.0)
        assert req is not None
        loader = DpLoaderSet(
            [str(sys_dir)], batch_size=2, type_map=["C", "O"], shuffle=False
        )
        loader.add_data_requirement(
            [
                DataRequirementItem(
                    "energy", 1, atomic=False, must=False, high_prec=True
                ),
                req,
            ]
        )
        sampled = make_stat_input(
            loader.systems, loader.dataloaders, nbatches=1, min_pair_dist=1.0
        )
        for entry in sampled:
            self.assertTrue(torch.all(entry["pair_margin"] >= 1.0))
        self.assertEqual(collect_observed_types(sampled, ["C", "O"]), ["C", "O"])
        bias, _ = compute_output_stats(sampled, ntypes=2, keys=["energy"])
        np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [3.5, 6.5])

    def test_collate_stat_batches_partitions_by_shared_label_signature(self) -> None:
        """collate_stat_batches partitions by keys, None fields, and all find_* flags."""
        self.assertEqual(collate_stat_batches([]), [])

        base = {
            "coord": np.zeros((2, 3), dtype=np.float32),
            "box": np.eye(3, dtype=np.float32).reshape(-1),
            "atype": np.array([0, 0], dtype=np.int32),
            "energy": np.array([7.0], dtype=np.float64),
            "find_energy": np.float32(1.0),
            "find_pair_margin": np.float32(1.0),
        }
        same_sig = {
            **base,
            "coord": np.ones((2, 3), dtype=np.float32),
            "atype": np.array([1, 1], dtype=np.int32),
            "energy": np.array([13.0], dtype=np.float64),
        }
        unlabeled = {**base, "energy": np.array([0.0]), "find_energy": np.float32(0.0)}
        no_margin = {**base, "find_pair_margin": np.float32(0.0)}
        non_pbc = {**base, "box": None}

        with torch.device("cpu"):
            batches = collate_stat_batches(
                [base, unlabeled, same_sig, no_margin, non_pbc]
            )
        self.assertEqual(len(batches), 4)
        # First-seen signature combines base + same_sig into one 2-frame batch.
        self.assertEqual(batches[0]["coord"].shape[0], 2)
        self.assertEqual(float(batches[0]["find_energy"]), 1.0)
        self.assertEqual(float(batches[0]["find_pair_margin"]), 1.0)
        # Remaining variants stay separated with their own flags / None fields.
        self.assertEqual(batches[1]["coord"].shape[0], 1)
        self.assertEqual(float(batches[1]["find_energy"]), 0.0)
        self.assertEqual(float(batches[2]["find_pair_margin"]), 0.0)
        self.assertIsNone(batches[3]["box"])


class TestObservedTypeStatFile(unittest.TestCase):
    """Test stat file save/load round-trip for observed_type."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir)

    def test_save_and_restore(self) -> None:
        stat_path = DPPath(self.tmpdir, mode="w")
        observed = ["H", "O"]
        _save_observed_type_to_file(stat_path, observed)
        restored = _restore_observed_type_from_file(DPPath(self.tmpdir))
        self.assertEqual(restored, observed)

    def test_restore_missing_file_in_update_mode(self) -> None:
        stat_path = DPPath(self.tmpdir, mode="a")
        result = _restore_observed_type_from_file(stat_path)
        self.assertIsNone(result)

    def test_restore_missing_file_in_read_mode(self) -> None:
        stat_path = DPPath(self.tmpdir, mode="r")
        with self.assertRaisesRegex(FileNotFoundError, "observed_type"):
            _restore_observed_type_from_file(stat_path)

    def test_restore_none_path(self) -> None:
        result = _restore_observed_type_from_file(None)
        self.assertIsNone(result)

    def test_save_none_path(self) -> None:
        # Should not raise
        _save_observed_type_to_file(None, ["H", "O"])


class TestObservedTypeTraining(unittest.TestCase):
    """Test observed_type persistence through training pipeline."""

    def setUp(self) -> None:
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.config["training"]["numb_steps"] = 1
        self.config["training"]["save_freq"] = 1
        data_file = [str(Path(__file__).parent / "water/data/single")]
        self.config["training"]["training_data"]["systems"] = data_file
        self.config["training"]["validation_data"]["systems"] = data_file
        from .model.test_permutation import (
            model_se_e2_a,
        )

        self.config["model"] = deepcopy(model_se_e2_a)
        self.config["model"]["type_map"] = ["O", "H", "Au"]

    def test_model_params_has_observed_type_in_info(self) -> None:
        """After training, model_params['info']['observed_type'] should be set."""
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        trainer = get_trainer(deepcopy(self.config))
        trainer.run()
        state = trainer.wrapper.state_dict()
        model_params = state["_extra_state"]["model_params"]
        self.assertIn("info", model_params)
        self.assertIn("observed_type", model_params["info"])
        observed = model_params["info"]["observed_type"]
        # Training data only has O and H
        self.assertIn("H", observed)
        self.assertIn("O", observed)
        self.assertNotIn("Au", observed)

    def test_model_def_script_has_observed_type(self) -> None:
        """model.model_def_script (str) should contain info.observed_type after training."""
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        trainer = get_trainer(deepcopy(self.config))
        trainer.run()
        # model_def_script is a JSON string on the model object
        script_str = trainer.model.model_def_script
        self.assertIsInstance(script_str, str)
        script_dict = json.loads(script_str)
        self.assertIn("info", script_dict)
        self.assertIn("observed_type", script_dict["info"])
        observed = script_dict["info"]["observed_type"]
        self.assertIn("H", observed)
        self.assertIn("O", observed)
        self.assertNotIn("Au", observed)

    def test_frozen_model_has_observed_type(self) -> None:
        """After freeze, the frozen model should carry observed_type via get_model_def_script."""
        from deepmd.infer import (
            DeepPot,
        )
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        from .common import (
            run_dp,
        )

        trainer = get_trainer(deepcopy(self.config))
        trainer.run()
        run_dp("dp --pt freeze")
        # Load frozen model via DeepPot and check model_def_script (dict)
        model = DeepPot("frozen_model.pth")
        script_dict = model.deep_eval.model_def_script
        self.assertIsInstance(script_dict, dict)
        self.assertIn("info", script_dict)
        self.assertIn("observed_type", script_dict["info"])
        observed = script_dict["info"]["observed_type"]
        self.assertIn("H", observed)
        self.assertIn("O", observed)
        self.assertNotIn("Au", observed)

    def test_deep_eval_get_observed_types_uses_metadata(self) -> None:
        """DeepEval.get_observed_types() should return metadata-based result."""
        from deepmd.infer import (
            DeepPot,
        )
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        from .common import (
            run_dp,
        )

        trainer = get_trainer(deepcopy(self.config))
        trainer.run()
        run_dp("dp --pt freeze")
        model = DeepPot("frozen_model.pth")
        observed = model.deep_eval.get_observed_types()
        self.assertEqual(observed["type_num"], 2)
        self.assertEqual(observed["observed_type"], ["H", "O"])

    def test_user_preset_observed_type(self) -> None:
        """User-specified observed_type in config['model']['info'] takes precedence."""
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        config = deepcopy(self.config)
        config["model"].setdefault("info", {})["observed_type"] = ["O", "H", "Au"]
        trainer = get_trainer(config)
        trainer.run()
        state = trainer.wrapper.state_dict()
        model_params = state["_extra_state"]["model_params"]
        observed = model_params["info"]["observed_type"]
        self.assertEqual(observed, ["O", "H", "Au"])

    def test_stat_file_caching(self) -> None:
        """Observed_type should be saved to and loaded from stat_file."""
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        config = deepcopy(self.config)
        config["training"]["stat_file"] = "stat_files"
        os.makedirs("stat_files", exist_ok=True)
        trainer = get_trainer(config)
        trainer.run()
        # The stat_file_path includes the type_map subdirectory
        stat_base = Path("stat_files") / " ".join(["O", "H", "Au"])
        observed_file = stat_base / "observed_type"
        if observed_file.exists():
            data = np.load(str(observed_file), allow_pickle=True)
            decoded = [x.decode() if isinstance(x, bytes) else x for x in data.tolist()]
            self.assertIn("H", decoded)
            self.assertIn("O", decoded)

    def tearDown(self) -> None:
        for f in os.listdir("."):
            if f.startswith("model") and f.endswith(".pt"):
                os.remove(f)
            if f in ["lcurve.out", "frozen_model.pth", "output.txt", "checkpoint"]:
                os.remove(f)
            if f in ["stat_files"]:
                shutil.rmtree(f)


class TestObservedTypeFallback(unittest.TestCase):
    """Test bias-based fallback for old models without metadata."""

    def test_deep_eval_fallback(self) -> None:
        """When model_def_script has no observed_type in info, fallback to bias-based."""
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            config = json.load(f)
        config["training"]["numb_steps"] = 1
        config["training"]["save_freq"] = 1
        data_file = [str(Path(__file__).parent / "water/data/single")]
        config["training"]["training_data"]["systems"] = data_file
        config["training"]["validation_data"]["systems"] = data_file
        from .model.test_permutation import (
            model_se_e2_a,
        )

        config["model"] = deepcopy(model_se_e2_a)
        config["model"]["type_map"] = ["O", "H", "Au"]

        from deepmd.infer import (
            DeepPot,
        )
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        from .common import (
            run_dp,
        )

        trainer = get_trainer(deepcopy(config))
        trainer.run()
        run_dp("dp --pt freeze")

        model = DeepPot("frozen_model.pth")
        # Simulate old model by removing observed_type from info
        model.deep_eval.model_def_script.get("info", {}).pop("observed_type", None)
        observed = model.deep_eval.get_observed_types()
        # Should still work via bias-based fallback
        self.assertIn("type_num", observed)
        self.assertIn("observed_type", observed)
        self.assertGreater(observed["type_num"], 0)

    def tearDown(self) -> None:
        for f in os.listdir("."):
            if f.startswith("model") and f.endswith(".pt"):
                os.remove(f)
            if f in ["lcurve.out", "frozen_model.pth", "output.txt", "checkpoint"]:
                os.remove(f)
            if f in ["stat_files"]:
                shutil.rmtree(f)


class TestPairTabObservedType(unittest.TestCase):
    """Test observed_type collection for PairTabAtomicModel."""

    @patch("numpy.loadtxt")
    def setUp(self, mock_loadtxt) -> None:
        from deepmd.pt.model.atomic_model import (
            PairTabAtomicModel,
        )

        # 3 types -> ntypes*(ntypes+1)/2 = 6 energy columns -> 7 total columns
        mock_loadtxt.return_value = np.array(
            [
                [0.005, 1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
                [0.01, 0.8, 1.6, 2.4, 1.2, 2.0, 2.8],
                [0.015, 0.5, 1.0, 1.5, 0.75, 1.25, 1.75],
                [0.02, 0.25, 0.4, 0.75, 0.35, 0.6, 0.9],
            ]
        )
        self.model = PairTabAtomicModel(
            tab_file="dummy_path", rcut=0.02, sel=2, type_map=["H", "O", "Au"]
        )
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir)

    def _make_sampled(self, atypes: list[list[list[int]]]) -> list[dict]:
        """Create mock sampled data from atype arrays."""
        return [{"atype": torch.tensor(a, device="cpu")} for a in atypes]

    def test_compute_observed_type_from_data(self) -> None:
        """PairTab should collect observed types from sampled data."""
        sampled = self._make_sampled([[[0, 1, 0, 1]]])  # H and O only
        self.model.compute_or_load_stat(
            lambda: sampled,
            stat_file_path=DPPath(self.tmpdir, mode="w"),
            compute_or_load_out_stat=False,
        )
        self.assertIsNotNone(self.model.observed_type)
        self.assertIn("H", self.model.observed_type)
        self.assertIn("O", self.model.observed_type)
        self.assertNotIn("Au", self.model.observed_type)

    def test_preset_observed_type_takes_priority(self) -> None:
        """Preset observed_type should override data-based computation."""
        sampled = self._make_sampled([[[0, 1]]])  # H and O in data
        preset = ["H", "O", "Au"]
        self.model.compute_or_load_stat(
            lambda: sampled,
            stat_file_path=DPPath(self.tmpdir, mode="w"),
            compute_or_load_out_stat=False,
            preset_observed_type=preset,
        )
        self.assertEqual(self.model.observed_type, preset)


class TestDPZBLObservedType(unittest.TestCase):
    """Test observed_type propagation in DPZBLLinearEnergyAtomicModel.

    The parent LinearEnergyAtomicModel computes observed type once, then
    propagates it to sub-models via preset_observed_type to avoid redundant
    computation.
    """

    def setUp(self) -> None:
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.config["training"]["numb_steps"] = 1
        self.config["training"]["save_freq"] = 1
        data_file = [str(Path(__file__).parent / "water/data/single")]
        self.config["training"]["training_data"]["systems"] = data_file
        self.config["training"]["validation_data"]["systems"] = data_file

        from .model.test_permutation import (
            model_zbl,
        )

        self.config["model"] = deepcopy(model_zbl)

    def test_parent_observed_type_from_data(self) -> None:
        """Parent (linear) model should collect observed types from data."""
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        trainer = get_trainer(deepcopy(self.config))
        trainer.run()
        observed = trainer.model.atomic_model.observed_type
        self.assertIsNotNone(observed)
        # Training data only has O and H (model_zbl type_map is ["O", "H", "B"])
        self.assertIn("H", observed)
        self.assertIn("O", observed)
        self.assertNotIn("B", observed)

    def test_submodels_get_propagated_observed_type(self) -> None:
        """Sub-models should receive parent's observed type via propagation."""
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )

        trainer = get_trainer(deepcopy(self.config))
        trainer.run()
        linear_model = trainer.model.atomic_model
        dp_model = linear_model.models[0]
        zbl_model = linear_model.models[1]
        # All three should have the same observed type (propagated from parent)
        self.assertEqual(dp_model.observed_type, linear_model.observed_type)
        self.assertEqual(zbl_model.observed_type, linear_model.observed_type)

    def tearDown(self) -> None:
        for f in os.listdir("."):
            if f.startswith("model") and f.endswith(".pt"):
                os.remove(f)
            if f in ["lcurve.out", "frozen_model.pth", "output.txt", "checkpoint"]:
                os.remove(f)


if __name__ == "__main__":
    unittest.main()
