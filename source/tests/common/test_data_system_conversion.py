# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import (
    nullcontext,
)
from pathlib import (
    Path,
)
from typing import (
    ClassVar,
)
from unittest.mock import (
    Mock,
    patch,
)

import h5py
import lmdb
import msgpack
import numpy as np

from deepmd.dpmodel.train.data import (
    print_data_summaries,
)
from deepmd.dpmodel.utils.lmdb_data import (
    LmdbDataReader,
    LmdbTestDataNlocView,
    is_lmdb,
    make_neighbor_stat_data,
)
from deepmd.dpmodel.utils.lmdb_data_system import LmdbDataSystem as NativeLmdbDataSystem
from deepmd.entrypoints.test import test as run_model_test
from deepmd.utils import (
    data_conversion,
    data_system,
)
from deepmd.utils.data import (
    DataRequirementItem,
)
from deepmd.utils.data_system import (
    LmdbDataSystem,
    get_data,
    process_systems,
    validate_backend_data_config,
)
from deepmd.utils.path import (
    DPPath,
)


def _write_minimal_deepmd_hdf5(file_name: str) -> None:
    with h5py.File(file_name, "w") as fp:
        system = fp.create_group("H")
        system.create_dataset("type.raw", data=np.array([0], dtype=np.int32))
        string_dtype = h5py.string_dtype(encoding="utf-8")
        system.create_dataset("type_map.raw", data=np.array(["H"], dtype=string_dtype))
        set_dir = system.create_group("set.000")
        set_dir.create_dataset("coord.npy", data=np.zeros((1, 3), dtype=np.float32))
        set_dir.create_dataset(
            "box.npy", data=np.eye(3, dtype=np.float32).reshape(1, 9)
        )


def _encode_array(arr: np.ndarray) -> dict:
    return {
        "type": str(arr.dtype),
        "shape": list(arr.shape),
        "data": arr.tobytes(),
    }


def _write_minimal_lmdb(path: str) -> None:
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    frame = {
        "atom_names": ["H"],
        "atom_numbs": [1],
        "atom_types": _encode_array(np.array([0], dtype=np.int64)),
        "cells": _encode_array(np.eye(3, dtype=np.float64) * 8.0),
        "coords": _encode_array(np.zeros((1, 3), dtype=np.float64)),
        "energies": _encode_array(np.array([0.0], dtype=np.float64)),
        "forces": _encode_array(np.zeros((1, 3), dtype=np.float64)),
    }
    metadata = {
        "nframes": 1,
        "frame_idx_fmt": "012d",
        "type_map": ["H"],
        "system_info": {
            "formula": "H",
            "natoms": [1],
            "nframes": 1,
        },
    }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        txn.put(b"000000000000", msgpack.packb(frame, use_bin_type=True))
    env.close()


def _write_repeated_lmdb(path: str, nframes: int) -> None:
    """Write a compact same-nloc LMDB suitable for bounded-I/O assertions."""
    env = lmdb.open(path, map_size=64 * 1024 * 1024)
    frame = {
        "atom_names": ["H"],
        "atom_numbs": [1],
        "atom_types": _encode_array(np.array([0], dtype=np.int64)),
        "cells": _encode_array(np.eye(3, dtype=np.float64) * 8.0),
        "coords": _encode_array(np.zeros((1, 3), dtype=np.float64)),
        "energies": _encode_array(np.array([0.0], dtype=np.float64)),
        "forces": _encode_array(np.zeros((1, 3), dtype=np.float64)),
    }
    packed_frame = msgpack.packb(frame, use_bin_type=True)
    metadata = {
        "nframes": nframes,
        "frame_idx_fmt": "012d",
        "frame_nlocs": [1] * nframes,
        "type_map": ["H"],
        "system_info": {
            "formula": "H",
            "natoms": [1],
            "nframes": nframes,
        },
    }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index in range(nframes):
            txn.put(f"{index:012d}".encode(), packed_frame)
    env.close()


def _write_mixed_nloc_lmdb(path: str) -> None:
    """Write two frames that exercise legacy mix:N padding."""
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    frames = []
    for nloc in (1, 2):
        frames.append(
            {
                "atom_names": ["H"],
                "atom_numbs": [nloc],
                "atom_types": _encode_array(np.zeros(nloc, dtype=np.int64)),
                "cells": _encode_array(np.eye(3, dtype=np.float64) * 8.0),
                "coords": _encode_array(np.zeros((nloc, 3), dtype=np.float64)),
                "energies": _encode_array(np.array([0.0], dtype=np.float64)),
                "forces": _encode_array(np.zeros((nloc, 3), dtype=np.float64)),
            }
        )
    metadata = {
        "nframes": 2,
        "frame_idx_fmt": "012d",
        "frame_nlocs": [1, 2],
        "type_map": ["H"],
        "system_info": {
            "formula": "H",
            "natoms": [1],
            "nframes": 2,
        },
    }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index, frame in enumerate(frames):
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame, use_bin_type=True))
    env.close()


def _write_mixed_pbc_lmdb(path: str) -> None:
    """Write equal-nloc periodic and non-periodic frames."""
    env = lmdb.open(path, map_size=10 * 1024 * 1024)
    frames = []
    for cell in (np.eye(3, dtype=np.float64) * 8.0, np.zeros((3, 3))):
        frames.append(
            {
                "atom_names": ["H"],
                "atom_numbs": [1],
                "atom_types": _encode_array(np.array([0], dtype=np.int64)),
                "cells": _encode_array(cell),
                "coords": _encode_array(np.zeros((1, 3), dtype=np.float64)),
                "energies": _encode_array(np.array([0.0], dtype=np.float64)),
                "forces": _encode_array(np.zeros((1, 3), dtype=np.float64)),
            }
        )
    metadata = {
        "nframes": 2,
        "frame_idx_fmt": "012d",
        "frame_nlocs": [1, 1],
        "type_map": ["H"],
        "system_info": {"formula": "H", "natoms": [1], "nframes": 2},
    }
    with env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        for index, frame in enumerate(frames):
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame, use_bin_type=True))
    env.close()


class _FakeMultiSystems:
    write_count = 0
    load_calls: ClassVar[list[tuple[str, str]]] = []
    to_calls: ClassVar[list[tuple[str, str, dict]]] = []

    def __init__(self, *systems) -> None:
        self.systems = list(systems)
        self.loaded = False

    def load_systems_from_file(self, file_name: str, fmt: str, *, labeled: bool = True):
        self.load_calls.append((file_name, fmt))
        self.loaded = True
        return self

    def __len__(self) -> int:
        return 1 if self.loaded or self.systems else 0

    def to(self, fmt: str, file_name: str, **kwargs) -> None:
        type(self).write_count += 1
        self.to_calls.append((fmt, file_name, kwargs))
        if fmt == "deepmd/hdf5":
            _write_minimal_deepmd_hdf5(file_name)
        elif fmt == "deepmd/lmdb":
            _write_minimal_lmdb(file_name)
        else:
            raise AssertionError(fmt)


class _FakeLabeledSystem:
    def __init__(self, file_name: str, fmt: str) -> None:
        self.file_name = file_name
        self.fmt = fmt


class TestDpdataFormatConversion(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)
        self.old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.old_cwd)
        self.source = self.root / "data.extxyz"
        self.source.write_text("1\nProperties=species:S:1:pos:R:3\nH 0 0 0\n")
        _FakeMultiSystems.write_count = 0
        _FakeMultiSystems.load_calls = []
        _FakeMultiSystems.to_calls = []
        self.fake_dpdata = types.SimpleNamespace(
            MultiSystems=_FakeMultiSystems,
            LabeledSystem=_FakeLabeledSystem,
        )

    def test_process_systems_defaults_to_deepmd_lmdb_and_reuses_cache(self) -> None:
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            systems = process_systems(str(self.source), fmt="extxyz")
            systems_again = process_systems(str(self.source), fmt="extxyz")

        self.assertEqual(systems, systems_again)
        self.assertEqual(_FakeMultiSystems.write_count, 1)
        self.assertEqual(_FakeMultiSystems.load_calls, [(str(self.source), "extxyz")])
        self.assertEqual(len(systems), 1)
        self.assertTrue(systems[0].endswith(".lmdb"))
        self.assertTrue(is_lmdb(systems[0]))
        self.assertTrue(Path(systems[0]).is_relative_to(self.root))
        self.assertEqual(Path(systems[0]).parent, self.root / ".deepmd_dpdata_cache")
        self.assertEqual(
            _FakeMultiSystems.to_calls,
            [("deepmd/lmdb", systems[0], {})],
        )

    def test_process_systems_cache_is_scoped_to_cwd(self) -> None:
        other_cwd = self.root / "run2"
        other_cwd.mkdir()

        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            systems = process_systems(str(self.source), fmt="extxyz")
            os.chdir(other_cwd)
            systems_other = process_systems(str(self.source), fmt="extxyz")

        self.assertNotEqual(systems, systems_other)
        self.assertEqual(_FakeMultiSystems.write_count, 2)
        self.assertEqual(Path(systems[0]).parent, self.root / ".deepmd_dpdata_cache")
        self.assertEqual(
            Path(systems_other[0]).parent,
            other_cwd / ".deepmd_dpdata_cache",
        )

    def test_process_systems_refreshes_existing_cache(self) -> None:
        """A source rewrite in one process must refresh its converted output."""
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            systems = process_systems(str(self.source), fmt="extxyz")
            output_mtime = Path(systems[0]).stat().st_mtime
            refreshed_mtime = output_mtime + 1.0
            os.utime(self.source, (refreshed_mtime, refreshed_mtime))
            systems_again = process_systems(str(self.source), fmt="extxyz")

        self.assertNotEqual(systems, systems_again)
        self.assertEqual(_FakeMultiSystems.write_count, 2)
        self.assertEqual(
            _FakeMultiSystems.to_calls,
            [("deepmd/lmdb", output, {}) for output in systems + systems_again],
        )

    def test_lmdb_alias_uses_canonical_dpdata_writer(self) -> None:
        """The legacy alias must share the canonical dpdata cache entry."""
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            systems = process_systems(str(self.source), fmt="extxyz", out_fmt="lmdb")

        self.assertEqual(
            _FakeMultiSystems.to_calls,
            [("deepmd/lmdb", systems[0], {})],
        )

    def test_lmdb_refresh_keeps_active_readers_on_their_generation(self) -> None:
        """Verify real dpdata output, including a refresh with live readers."""
        extxyz = (
            "1\n"
            "Properties=species:S:1:pos:R:3:forces:R:3 energy=0.0 "
            'Lattice="8 0 0 0 8 0 0 0 8"\n'
            "H 0 0 0 0 0 0\n"
        )
        self.source.write_text(extxyz)

        systems = process_systems(str(self.source), fmt="extxyz")
        (old_path,) = systems
        original = LmdbDataSystem(old_path, ["H"], batch_size=1)
        self.addCleanup(original.close)
        requirement = DataRequirementItem("energy", 1, atomic=False, must=True)
        original.add_data_requirements([requirement])
        self.assertEqual(float(original.get_batch()["energy"].item()), 0.0)

        original_stat = self.source.stat()
        self.source.write_text(extxyz.replace("energy=0.0", "energy=42.0"))
        os.utime(self.source, (original_stat.st_atime, original_stat.st_mtime - 86400))
        systems_again = process_systems(str(self.source), fmt="extxyz")

        (new_path,) = systems_again
        self.assertNotEqual(new_path, old_path)
        self.assertEqual(process_systems(str(self.source), fmt="extxyz"), [new_path])
        data = LmdbDataSystem(new_path, ["H"], batch_size=1)
        self.addCleanup(data.close)
        data.add_data_requirements([requirement])
        batch = data.get_batch()
        self.assertEqual(float(batch["energy"].item()), 42.0)
        self.assertEqual(float(original.get_batch()["energy"].item()), 0.0)
        original.close()
        with LmdbDataSystem(old_path, ["H"], batch_size=1) as reopened:
            reopened.add_data_requirements([requirement])
            self.assertEqual(float(reopened.get_batch()["energy"].item()), 0.0)
        self.assertEqual(batch["coord"].shape, (1, 3))
        self.assertEqual(batch["type"].shape, (1, 1))

    def test_cache_cleanup_unlinks_directory_symlink(self) -> None:
        """Cleanup must not recurse through a symlink outside the cache."""
        target = self.root / "outside"
        target.mkdir()
        sentinel = target / "keep.txt"
        sentinel.write_text("keep")
        link = self.root / ".deepmd_dpdata_cache" / "stale.tmp"
        link.parent.mkdir()
        link.symlink_to(target, target_is_directory=True)

        data_conversion._remove_path(link)

        self.assertFalse(link.exists())
        self.assertTrue(target.is_dir())
        self.assertEqual(sentinel.read_text(), "keep")

    def test_process_systems_converts_to_explicit_hdf5(self) -> None:
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            systems = process_systems(
                str(self.source), fmt="extxyz", out_fmt="deepmd/hdf5"
            )

        self.assertEqual(_FakeMultiSystems.write_count, 1)
        self.assertEqual(_FakeMultiSystems.load_calls, [(str(self.source), "extxyz")])
        self.assertEqual(len(systems), 1)
        self.assertTrue(systems[0].endswith("#/H"))

    def test_get_data_uses_format_conversion(self) -> None:
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            data = get_data(
                {
                    "systems": str(self.source),
                    "format": "auto",
                    "batch_size": 1,
                },
                0.0,
                ["H"],
                None,
            )
            self.addCleanup(data.close)

        self.assertEqual(data.get_nsystems(), 1)
        self.assertIsInstance(data, LmdbDataSystem)
        self.assertTrue(data.mixed_type)
        self.assertEqual(_FakeMultiSystems.load_calls, [(str(self.source), "extxyz")])
        batch = data.get_batch()
        self.assertIn("type", batch)
        self.assertIn("natoms_vec", batch)
        self.assertEqual(batch["coord"].shape, (1, 3))
        self.assertIsNot(data.data_systems[0], data)
        self.assertEqual(data.type_map, ["H"])
        self.assertEqual(data.data_systems[0].get_test()["coord"].shape, (1, 3))
        stat_set = data._load_set(data.dirs[0])
        self.assertEqual(stat_set["coord"].shape, (1, 3))
        self.assertEqual(stat_set["type"].shape, (1, 1))
        data.close()
        data.close()

    def test_multiple_lmdb_paths_use_native_group_composition(self) -> None:
        """Converted support preserves upstream's multiple-source data API."""
        lmdb_a = self.root / "a.lmdb"
        lmdb_b = self.root / "b.lmdb"
        _write_minimal_lmdb(str(lmdb_a))
        _write_minimal_lmdb(str(lmdb_b))
        data = get_data(
            {"systems": [str(lmdb_a), str(lmdb_b)], "batch_size": 1},
            0.0,
            ["H"],
            None,
        )
        self.addCleanup(data_system.close_data_systems, data)
        self.assertEqual(len(data.data_systems), 2)
        self.assertEqual(data.get_batch()["coord"].shape, (1, 3))

    def test_lmdb_stack_frames_rejects_empty_batch(self) -> None:
        lmdb_path = self.root / "empty-batch.lmdb"
        _write_minimal_lmdb(str(lmdb_path))
        data = LmdbDataSystem(str(lmdb_path), ["H"], batch_size=1)
        self.addCleanup(data.close)

        with self.assertRaisesRegex(ValueError, "empty LMDB frame batch"):
            data._stack_frames([])

    def test_requirements_can_be_registered_after_adapter_construction(self) -> None:
        """PBC probing must not freeze the model's label contract."""
        lmdb_path = self.root / "requirements.lmdb"
        _write_minimal_lmdb(str(lmdb_path))
        data = LmdbDataSystem(str(lmdb_path), ["H"], batch_size=[1])
        self.addCleanup(data.close)

        data.add_data_requirements(
            [DataRequirementItem("energy", 1, atomic=False, must=True)]
        )
        batch = data.get_batch()

        self.assertEqual(batch["energy"].shape, (1, 1))
        self.assertEqual(float(batch["find_energy"]), 1.0)

    def test_legacy_collation_ands_find_flags(self) -> None:
        lmdb_path = self.root / "find-flags.lmdb"
        _write_minimal_lmdb(str(lmdb_path))
        data = LmdbDataSystem(str(lmdb_path), ["H"], batch_size=2)
        self.addCleanup(data.close)
        data.add_data_requirements(
            [DataRequirementItem("energy", 1, atomic=False, must=False)]
        )
        first = data._reader.peek_frame(0)
        second = {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in first.items()
        }
        second["find_energy"] = np.float32(0.0)

        batch = data._stack_frames([first, second])

        self.assertEqual(float(batch["find_energy"]), 0.0)

    def test_neighbor_stat_reads_are_sampled_and_chunked(self) -> None:
        """A large same-nloc group must never be decoded as one Python list."""
        lmdb_path = self.root / "bounded.lmdb"
        _write_repeated_lmdb(str(lmdb_path), 2101)
        data = LmdbDataSystem(str(lmdb_path), ["H"], batch_size=1000)
        self.addCleanup(data.close)

        set_indices = data._group_views.set_indices
        total_sampled = sum(len(indices) for indices in set_indices.values())
        self.assertEqual(total_sampled, 2000)
        self.assertLessEqual(max(len(indices) for indices in set_indices.values()), 128)
        first = data._load_set(data.dirs[0])
        self.assertLessEqual(first["coord"].shape[0], 128)
        self.assertEqual(data.get_stat_nsystems(), 1)
        self.assertEqual(data.get_stat_numb_batches(0), 17)
        self.assertEqual(data.get_stat_batch(0)["coord"].shape, (128, 3))

    def test_legacy_lmdb_builds_views_once_per_used_availability_contract(self) -> None:
        """Defer scans until needed, and keep views for unrelated registrations."""
        path = self.root / "lazy-views.lmdb"
        _write_repeated_lmdb(str(path), 4)
        with lmdb.open(str(path)) as env, env.begin(write=True) as txn:
            for frame_number, field in ((1, "energies"), (2, "forces"), (3, "cells")):
                key = f"{frame_number:012d}".encode()
                frame = msgpack.unpackb(txn.get(key), raw=False)
                del frame[field]
                txn.put(key, msgpack.packb(frame, use_bin_type=True))

        for early_consumer in (False, True):
            with (
                self.subTest(early_consumer=early_consumer),
                patch.object(
                    LmdbDataReader,
                    "_scan_exact_availability",
                    autospec=True,
                    side_effect=LmdbDataReader._scan_exact_availability,
                ) as scan,
                patch(
                    "deepmd.dpmodel.utils.lmdb_data.LmdbTestDataNlocView",
                    wraps=LmdbTestDataNlocView,
                ) as rebuild,
                LmdbDataSystem(str(path), ["H"], batch_size=4, seed=0) as data,
            ):
                if early_consumer:
                    self.assertEqual(data.nbatches, [2])
                    self.assertEqual(data.get_stat_nsystems(), 2)
                expected_before = int(early_consumer)
                data.add("energy", 1)
                data.add("force", 3, atomic=True)
                self.assertEqual(scan.call_count, expected_before)
                self.assertEqual(rebuild.call_count, 2 * expected_before)

                self.assertEqual(data.nbatches, [4])
                views = data.data_systems
                batches = data._sampler.batches()
                self.assertEqual(len(views), 4)
                self.assertEqual(scan.call_count, expected_before + 1)
                self.assertEqual(rebuild.call_count, 2 * expected_before + 4)
                self.assertEqual(scan.call_args.args[1], ("box", "energy", "force"))

                data.add("energy", 1, high_prec=True)
                self.assertTrue(data.get_data_dict()["energy"]["high_prec"])
                self.assertIs(data.data_systems, views)
                self.assertIs(data._sampler.batches(), batches)
                self.assertEqual(scan.call_count, expected_before + 1)
                self.assertEqual(rebuild.call_count, 2 * expected_before + 4)

                expected_groups = {
                    (True, True, True),
                    (True, False, True),
                    (True, True, False),
                    (False, True, True),
                }
                observed = set()
                for _ in range(4):
                    batch = data.get_batch()
                    observed.add(
                        tuple(
                            bool(batch[f"find_{key}"])
                            for key in ("box", "energy", "force")
                        )
                    )
                self.assertEqual(observed, expected_groups)

    def test_native_lmdb_defers_stat_groups_until_requirements_are_registered(
        self,
    ) -> None:
        """Skip the box-only scan when the trainer adds labels before use."""
        path = self.root / "lazy-native-groups.lmdb"
        _write_repeated_lmdb(str(path), 4)
        with patch.object(
            LmdbDataReader,
            "_scan_exact_availability",
            autospec=True,
            side_effect=LmdbDataReader._scan_exact_availability,
        ) as scan:
            data = NativeLmdbDataSystem(str(path), ["H"], batch_size=1, num_workers=0)
            self.addCleanup(data.close)
            data.add_data_requirements([DataRequirementItem("energy", 1)])
            scan.assert_not_called()

            self.assertEqual(data.get_stat_nsystems(), 1)
            self.assertEqual(scan.call_args.args[1], ("box", "energy"))
            self.assertEqual(scan.call_count, 1)

            groups = data._stat_groups
            data.add_data_requirements(
                [DataRequirementItem("energy", 1, high_prec=True)]
            )
            self.assertIs(data._stat_groups, groups)
            np.testing.assert_array_equal(data.get_stat_batch(0)["energy"], [[0.0]])
            self.assertEqual(scan.call_count, 1)

    def test_grouped_lmdb_summary_defers_scan_until_requirements_are_registered(
        self,
    ) -> None:
        """Preliminary grouped summary must not scan LMDB leaves before loss labels."""
        leaf_a = self.root / "grouped-leaf-a.lmdb"
        leaf_b = self.root / "grouped-leaf-b.lmdb"
        _write_repeated_lmdb(str(leaf_a), 4)
        with lmdb.open(str(leaf_a)) as env, env.begin(write=True) as txn:
            for frame_number, field in ((1, "energies"), (2, "forces"), (3, "cells")):
                key = f"{frame_number:012d}".encode()
                frame = msgpack.unpackb(txn.get(key), raw=False)
                del frame[field]
                txn.put(key, msgpack.packb(frame, use_bin_type=True))
        _write_mixed_pbc_lmdb(str(leaf_b))

        requirements = [
            DataRequirementItem("energy", 1, atomic=False, must=False),
            DataRequirementItem("force", 3, atomic=True, must=False),
        ]

        def native_factory(
            path: str, batch_size: int | str, auto_prob: str | None
        ) -> NativeLmdbDataSystem:
            return NativeLmdbDataSystem(
                path,
                type_map=["H"],
                batch_size=batch_size,
                auto_prob_style=auto_prob,
                seed=0,
                num_workers=0,
            )

        for adapter_name, lmdb_factory in (
            ("native", native_factory),
            ("legacy", None),
        ):
            for auto_prob in ("prob_sys_size", "prob_uniform"):
                with self.subTest(adapter=adapter_name, auto_prob=auto_prob):
                    config = {
                        "systems": [str(leaf_a), str(leaf_b)],
                        "batch_size": 4,
                        "auto_prob": auto_prob,
                    }
                    # Reference group registering requirements before any summary.
                    ref = get_data(
                        config, 0, ["H"], None, lmdb_factory=lmdb_factory, seed=0
                    )
                    self.addCleanup(ref.close)
                    ref.add_data_requirements(requirements)
                    expected_probs = ref.component_probabilities.copy()
                    expected_nbatches = list(ref.nbatches)
                    ref.close()

                    with patch.object(
                        LmdbDataReader,
                        "_scan_exact_availability",
                        autospec=True,
                        side_effect=LmdbDataReader._scan_exact_availability,
                    ) as scan:
                        data = get_data(
                            config, 0, ["H"], None, lmdb_factory=lmdb_factory, seed=0
                        )
                        self.addCleanup(data.close)
                        self.assertFalse(data.sampling_weights_ready)
                        scan.assert_not_called()

                        # Entrypoint order: summary before loss requirements.
                        with self.assertLogs(
                            "deepmd.utils.data_group", level="INFO"
                        ) as early_logs:
                            print_data_summaries({"Default": data}, {"Default": None})
                        scan.assert_not_called()
                        self.assertTrue(
                            any(
                                "batch probability deferred" in msg
                                for msg in early_logs.output
                            )
                        )

                        data.add_data_requirements(requirements)
                        scan.assert_not_called()

                        # First stats + batch-plan access scans each leaf once
                        # with the final optional keys.
                        self.assertEqual(data.get_stat_nsystems(), 6)
                        self.assertEqual(data.nbatches, expected_nbatches)
                        self.assertEqual(data.nbatches, [4, 2])
                        np.testing.assert_allclose(
                            data.component_probabilities, expected_probs
                        )
                        batch = data.get_batch()
                        self.assertIn("coord", batch)
                        self.assertEqual(scan.call_count, 2)
                        self.assertEqual(
                            [call.args[1] for call in scan.call_args_list],
                            [("box", "energy", "force"), ("box", "energy", "force")],
                        )
                        # Exact periodic/nonperiodic separation is preserved.
                        pbc_flags = {
                            bool(float(data.get_stat_batch(i)["find_box"]) > 0.5)
                            for i in range(data.get_stat_nsystems())
                        }
                        self.assertEqual(pbc_flags, {False, True})

                        # Once plans are cached, print_summary logs exact
                        # probabilities without triggering any extra scan.
                        self.assertTrue(data.sampling_weights_ready)
                        with self.assertLogs(
                            "deepmd.utils.data_group", level="INFO"
                        ) as ready_logs:
                            data.print_summary("training")
                        self.assertEqual(scan.call_count, 2)
                        self.assertTrue(
                            any(
                                "batch probability " in msg and "deferred" not in msg
                                for msg in ready_logs.output
                            )
                        )

    def test_grouped_lmdb_configured_prob_summary_and_legacy_add_invalidation(
        self,
    ) -> None:
        """Configured group probabilities defer scans, and legacy add invalidates."""
        leaf_a = self.root / "grouped-cfg-a.lmdb"
        leaf_b = self.root / "grouped-cfg-b.lmdb"
        _write_repeated_lmdb(str(leaf_a), 4)
        with lmdb.open(str(leaf_a)) as env, env.begin(write=True) as txn:
            key = b"000000000001"
            frame = msgpack.unpackb(txn.get(key), raw=False)
            del frame["energies"]
            txn.put(key, msgpack.packb(frame, use_bin_type=True))
        _write_repeated_lmdb(str(leaf_b), 2)

        config = [
            {"systems": str(leaf_a), "batch_size": 4, "prob": 0.25},
            {"systems": str(leaf_b), "batch_size": 4},
        ]
        with patch.object(
            LmdbDataReader,
            "_scan_exact_availability",
            autospec=True,
            side_effect=LmdbDataReader._scan_exact_availability,
        ) as scan:
            data = get_data(config, 0, ["H"], None, seed=0)
            self.addCleanup(data.close)
            with self.assertLogs("deepmd.utils.data_group", level="INFO") as logs:
                data.print_summary("training")
            scan.assert_not_called()
            self.assertTrue(
                any("configured batch probability 0.25" in msg for msg in logs.output)
            )
            self.assertTrue(
                any("batch probability deferred" in msg for msg in logs.output)
            )

        # Legacy add() on GroupedDataSystem must invalidate cached probabilities.
        unassigned = get_data(
            {"systems": [str(leaf_a), str(leaf_b)], "batch_size": 4},
            0,
            ["H"],
            None,
            seed=0,
        )
        self.addCleanup(unassigned.close)
        np.testing.assert_allclose(unassigned.component_probabilities, [0.5, 0.5])
        unassigned.add("energy", 1)
        np.testing.assert_allclose(
            unassigned.component_probabilities, [2.0 / 3.0, 1.0 / 3.0]
        )

    def test_mix_batch_pads_different_atom_counts(self) -> None:
        lmdb_path = self.root / "mixed.lmdb"
        _write_mixed_nloc_lmdb(str(lmdb_path))
        data = LmdbDataSystem(str(lmdb_path), ["H"], batch_size="mix:4", seed=0)
        self.addCleanup(data.close)

        batch = data.get_batch()

        self.assertEqual(batch["coord"].shape, (2, 6))
        self.assertEqual(batch["type"].shape, (2, 2))
        self.assertIn(-1, batch["type"])

    def test_periodic_and_nonperiodic_frames_are_separate_views(self) -> None:
        lmdb_path = self.root / "mixed-pbc.lmdb"
        _write_mixed_pbc_lmdb(str(lmdb_path))
        data = LmdbDataSystem(str(lmdb_path), ["H"], batch_size=2, seed=0)
        self.addCleanup(data.close)

        self.assertEqual(len(data.data_systems), 2)
        self.assertEqual({view.pbc for view in data.data_systems}, {False, True})
        batches = [data.get_batch(), data.get_batch()]
        self.assertEqual({float(batch["find_box"]) for batch in batches}, {0.0, 1.0})

    def test_dp_test_partitions_equal_nloc_by_periodicity(self) -> None:
        """The real test router must never send mixed PBC to one evaluator."""
        lmdb_path = self.root / "mixed-pbc.lmdb"
        _write_mixed_pbc_lmdb(str(lmdb_path))
        for shuffle in (False, True):
            observed = []

            def evaluate(data, *args, **kwargs):
                batch = data.get_test()
                observed.append(data.pbc)
                self.assertEqual(bool(batch["find_box"]), data.pbc)
                self.assertEqual(batch["coord"].shape[0], 1)
                return {}

            model = Mock()
            model.get_type_map.return_value = ["H"]
            tester = Mock()
            tester.run.side_effect = evaluate
            with (
                patch("deepmd.entrypoints.test.DeepEval", return_value=model),
                patch("deepmd.entrypoints.test.build_tester", return_value=tester),
            ):
                run_model_test(
                    model="unused.pb",
                    system=str(lmdb_path),
                    datafile=None,
                    numb_test=0,
                    rand_seed=17,
                    shuffle_test=shuffle,
                    detail_file=None,
                    atomic=False,
                )
            self.assertCountEqual(observed, [False, True])

    def test_multiple_conversion_inputs_use_grouped_readers(self) -> None:
        """Each input has its own cache and composes through the native API."""
        second = self.root / "second.extxyz"
        second.write_text(self.source.read_text())
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            data = get_data(
                {
                    "systems": [str(self.source), str(second)],
                    "format": "extxyz",
                    "batch_size": 1,
                    "auto_prob": "prob_uniform",
                },
                0,
                ["H"],
                None,
            )
        self.addCleanup(data.close)
        self.assertEqual(_FakeMultiSystems.write_count, 2)
        self.assertEqual(len(data.children), 2)
        self.assertEqual(data.get_batch()["coord"].shape, (1, 3))
        # A grouped checkpoint must restore the next batch, not its prefetch.
        state = data.state_dict()
        expected = data.get_batch()
        data.load_state_dict(state)
        np.testing.assert_array_equal(data.get_batch()["coord"], expected["coord"])

    def test_native_discovery_excludes_converted_cache(self) -> None:
        """A later native group must not pick up an earlier conversion."""
        native = self.root / "native.lmdb"
        _write_minimal_lmdb(str(native))
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            converted = process_systems(str(self.source), fmt="extxyz")
        self.assertEqual(process_systems(str(self.root)), [str(native)])
        self.assertEqual(process_systems(str(self.root), ["*.lmdb"]), [str(native)])
        # Explicit cache paths remain valid, including the converter's own
        # output discovery for non-LMDB formats.
        self.assertEqual(process_systems(converted), converted)
        self.assertEqual(process_systems(str(Path(converted[0]).parent)), converted)

    def test_legacy_composition_rejects_mixed_type_mismatch(self) -> None:
        """NPY/HDF5 and LMDB cannot feed inconsistent legacy stat columns."""
        native = self.root / "native.hdf5"
        _write_minimal_deepmd_hdf5(str(native))
        path = self.root / "data.lmdb"
        _write_minimal_lmdb(str(path))
        acquired = []

        def factory(path, batch_size, auto_prob):
            data = LmdbDataSystem(path, ["H"], batch_size, auto_prob)
            acquired.append(data)
            return data

        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                config = (
                    [{"systems": str(path)}, {"systems": str(native)}]
                    if grouped
                    else {"systems": [str(path), str(native)]}
                )
                with self.assertRaisesRegex(ValueError, "agree on mixed_type"):
                    get_data(config, 0, ["H"], None, lmdb_factory=factory)
                self.assertTrue(acquired[-1]._closed)

    def test_pt_expt_composition_rejects_mixed_type_mismatch(self) -> None:
        """A backend-provided LMDB factory must obey the same stat invariant."""
        from deepmd.pt_expt.utils.lmdb_dataset import (
            LmdbDataSystem as PtExptLmdbDataSystem,
        )

        native = self.root / "native.hdf5"
        _write_minimal_deepmd_hdf5(str(native))
        path = self.root / "data.lmdb"
        _write_minimal_lmdb(str(path))

        def factory(path, batch_size, auto_prob):
            return PtExptLmdbDataSystem(
                path, ["H"], batch_size, auto_prob, num_workers=0
            )

        with self.assertRaisesRegex(ValueError, "agree on mixed_type"):
            get_data(
                {"systems": [str(path), str(native)]},
                0,
                ["H"],
                None,
                lmdb_factory=factory,
            )

    def test_mixed_type_numpy_and_lmdb_composition_is_supported(self) -> None:
        """Cross-format grouping is valid when legacy stat columns agree."""
        from deepmd.pt_expt.utils.lmdb_dataset import (
            LmdbDataSystem as PtExptLmdbDataSystem,
        )

        native = self.root / "mixed.hdf5"
        _write_minimal_deepmd_hdf5(str(native))
        with h5py.File(native, "a") as handle:
            handle.create_dataset(
                "H/set.000/real_atom_types.npy", data=np.zeros((1, 1), dtype=np.int32)
            )
        path = self.root / "mixed.lmdb"
        _write_minimal_lmdb(str(path))
        for adapter in (LmdbDataSystem, PtExptLmdbDataSystem):
            adapter_options = (
                {"num_workers": 0} if adapter is PtExptLmdbDataSystem else {}
            )
            for grouped in (False, True):
                with self.subTest(adapter=adapter.__name__, grouped=grouped):
                    config = (
                        [{"systems": str(path)}, {"systems": str(native)}]
                        if grouped
                        else {"systems": [str(path), str(native)]}
                    )
                    data = get_data(
                        config,
                        0,
                        ["H"],
                        None,
                        lmdb_factory=lambda path, batch_size, auto_prob: adapter(
                            path, ["H"], batch_size, auto_prob, **adapter_options
                        ),
                    )
                    try:
                        batch = data.get_batch()
                        self.assertIn("real_natoms_vec", batch)
                        np.testing.assert_array_equal(
                            batch["real_natoms_vec"], [[1, 1, 1]]
                        )
                    finally:
                        data_system.close_data_systems(data)

    def test_legacy_lmdb_task_weights_count_retained_frames(self) -> None:
        """Automatic task weights use frame counts, including filtering."""
        from deepmd.dpmodel.utils.training_utils import (
            resolve_model_prob,
        )

        many = self.root / "many.lmdb"
        filtered = self.root / "filtered.lmdb"
        _write_repeated_lmdb(str(many), 4)
        _write_mixed_nloc_lmdb(str(filtered))
        with (
            get_data({"systems": str(many)}, 0, ["H"], None) as first,
            get_data(
                {"systems": str(filtered), "batch_size": "filter:1"},
                0,
                ["H"],
                None,
            ) as second,
        ):
            np.testing.assert_allclose(
                resolve_model_prob(
                    ["many", "filtered"], None, {"many": first, "filtered": second}
                ),
                [0.8, 0.2],
            )
            self.assertEqual(first.get_nsystems(), 1)
            self.assertEqual(second.get_model_sampling_size(), 1)

    def test_group_construction_failure_closes_completed_readers(self) -> None:
        """Factories retain ownership until every group is constructed."""
        paths = [self.root / "valid.lmdb", self.root / "later.lmdb"]
        for path in paths:
            _write_minimal_lmdb(str(path))
        acquired = []

        def factory(path, batch_size, auto_prob):
            if acquired:
                raise ValueError("later source failed")
            reader = LmdbDataSystem(path, ["H"], batch_size, auto_prob)
            acquired.append(reader)
            return reader

        with self.assertRaisesRegex(ValueError, "later source failed"):
            get_data(
                {"systems": list(map(str, paths)), "batch_size": 1},
                0,
                ["H"],
                None,
                lmdb_factory=factory,
            )
        self.assertTrue(acquired[0]._closed)

    def test_rare_nonperiodic_frame_outside_probe_is_partitioned(self) -> None:
        """A single missed box must never disable PBC on its periodic neighbors."""
        path = self.root / "rare-pbc.lmdb"
        _write_repeated_lmdb(str(path), 300)
        probe = {300 * i // 256 for i in range(256)}
        rare = next(i for i in range(300) if i not in probe)
        with lmdb.open(str(path)) as env, env.begin(write=True) as txn:
            key = f"{rare:012d}".encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            frame["cells"] = _encode_array(np.zeros((3, 3)))
            txn.put(key, msgpack.packb(frame, use_bin_type=True))
        data = LmdbDataSystem(str(path), ["H"], batch_size=32, seed=0)
        self.addCleanup(data.close)
        self.assertEqual({view.pbc for view in data.data_systems}, {False, True})
        seen = {False: 0, True: 0}
        for _ in range(data.get_batch_pass_length()):
            batch = data.get_batch()
            periodic = bool(batch["find_box"])
            cells = batch["box"].reshape(-1, 9)
            self.assertTrue(np.all(np.any(cells != 0, axis=1) == periodic))
            self.assertEqual(len(batch["default_mesh"]), 7 if periodic else 1)
            seen[periodic] += len(cells)
        self.assertEqual(seen, {False: 1, True: 299})
        # Full-validation views use their own availability index.
        groups = data._test_data.availability_groups(np.arange(300))
        self.assertEqual(sorted(map(len, groups)), [1, 299])
        neighbor_data = make_neighbor_stat_data(str(path), ["H"])
        self.assertEqual(
            {view.pbc for view in neighbor_data.data_systems}, {False, True}
        )
        for view in neighbor_data.data_systems:
            box = view._load_set(view.dirs[0])["box"]
            self.assertEqual(box is not None, view.pbc)

    def test_legacy_composition_counts_obey_mixed_type_invariant(self) -> None:
        """Independent per-type maxima must not overrun the padded atom axis."""
        path = self.root / "compositions.lmdb"
        _write_repeated_lmdb(str(path), 2)
        with lmdb.open(str(path)) as env, env.begin(write=True) as txn:
            frame = msgpack.unpackb(txn.get(b"000000000001"), raw=False)
            metadata = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
            metadata["type_map"] = ["H", "O"]
            txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
            frame["atom_names"] = ["H", "O"]
            frame["atom_numbs"] = [0, 1]
            frame["atom_types"] = _encode_array(np.array([1], dtype=np.int64))
            txn.put(b"000000000001", msgpack.packb(frame, use_bin_type=True))
        data = LmdbDataSystem(str(path), ["H", "O"], batch_size=2, seed=0)
        self.addCleanup(data.close)
        batch = data.get_batch()
        np.testing.assert_array_equal(batch["natoms_vec"], [1, 1, 1, 0])
        self.assertEqual(
            set(map(tuple, batch["real_natoms_vec"])), {(1, 1, 1, 0), (1, 1, 0, 1)}
        )

    def test_lmdb_sys_probs_fail_before_conversion(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not support explicit sys_probs"):
            get_data(
                {
                    "systems": str(self.source),
                    "format": "extxyz",
                    "batch_size": 1,
                    "sys_probs": [1.0],
                },
                0.0,
                ["H"],
                None,
            )

        self.assertEqual(_FakeMultiSystems.write_count, 0)

    def test_paddle_rejects_default_lmdb_before_conversion(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "Paddle backend"):
            validate_backend_data_config(
                {"systems": str(self.source), "format": "extxyz"},
                backend_name="Paddle",
                lmdb_supported=False,
            )

        self.assertEqual(_FakeMultiSystems.write_count, 0)

    def test_waiter_checks_source_only_after_lock_release(self) -> None:
        output = self.root / "wait.lmdb"
        output.mkdir()
        lock_path = output.with_suffix(".lmdb.lock")
        lock_path.write_text(
            json.dumps(
                {
                    "hostname": data_conversion.socket.gethostname(),
                    "pid": os.getpid(),
                    "process_start": data_conversion._process_start_time(os.getpid()),
                }
            )
        )
        waits = 0

        def release_after_long_valid_conversion(_seconds: float) -> None:
            nonlocal waits
            waits += 1
            if waits == 301:
                lock_path.unlink()

        with (
            patch.object(
                data_conversion.time, "sleep", release_after_long_valid_conversion
            ),
            patch.object(
                data_conversion,
                "_current_conversion",
                return_value=output,
            ) as is_current,
        ):
            self.assertEqual(
                data_conversion._wait_for_conversion(self.source, output, lock_path),
                output,
            )

        self.assertEqual(waits, 301)
        is_current.assert_called_once_with(self.source, output)

    def test_dead_conversion_owner_is_recovered(self) -> None:
        lock_path = self.root / "dead.lock"
        lock_path.write_text(
            json.dumps(
                {
                    "hostname": data_conversion.socket.gethostname(),
                    "pid": 2147483647,
                    "process_start": "missing",
                }
            )
        )

        self.assertTrue(data_conversion._recover_stale_conversion_lock(lock_path))
        self.assertFalse(lock_path.exists())

    def test_directory_publication_rolls_back_on_failure(self) -> None:
        output = self.root / "published"
        output.mkdir()
        (output / "old.txt").write_text("old")
        staged = self.root / "staged"
        staged.mkdir()
        (staged / "new.txt").write_text("new")
        real_replace = os.replace
        calls = 0

        def fail_publication(source: str | Path, target: str | Path) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("publish failed")
            real_replace(source, target)

        with patch.object(data_conversion.os, "replace", fail_publication):
            with self.assertRaisesRegex(OSError, "publish failed"):
                data_conversion._publish_conversion_output(staged, output)

        self.assertEqual((output / "old.txt").read_text(), "old")
        self.assertFalse((output / "new.txt").exists())

    def test_unlabeled_input_uses_dpdata_unlabeled_loader(self) -> None:
        class UnlabeledMultiSystems(_FakeMultiSystems):
            calls: ClassVar[list[bool]] = []

            def load_systems_from_file(
                self, file_name: str, fmt: str, *, labeled: bool = True
            ):
                type(self).calls.append(labeled)
                if labeled:
                    raise ValueError("missing labels")
                self.loaded = True
                return self

        UnlabeledMultiSystems.calls = []
        fake_dpdata = types.SimpleNamespace(
            MultiSystems=UnlabeledMultiSystems,
            LabeledSystem=_FakeLabeledSystem,
        )

        with patch.dict(sys.modules, {"dpdata": fake_dpdata}):
            data = get_data(
                {"systems": str(self.source), "format": "extxyz", "labeled": False},
                0,
                ["H"],
                None,
            )
            self.addCleanup(data.close)

        self.assertEqual(UnlabeledMultiSystems.calls, [False])
        self.assertIsInstance(data, LmdbDataSystem)

    def test_partially_labeled_ase_input_does_not_fall_back(self) -> None:
        """A later frame missing energy must not discard the earlier labels."""
        from ase.calculators.calculator import (
            PropertyNotImplementedError,
        )

        labeled = (
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=1.0\nH 0 0 0 0 0 0\n"
        )
        unlabeled = "1\nProperties=species:S:1:pos:R:3:forces:R:3\nH 1 0 0 0 0 0\n"
        self.source.write_text(labeled + unlabeled)
        with self.assertRaises(PropertyNotImplementedError):
            process_systems(str(self.source), fmt="ase")
        output = data_conversion._conversion_cache_path(
            self.source, "ase/structure", "deepmd/lmdb"
        )
        self.assertFalse(output.exists())
        self.assertFalse(data_conversion._conversion_manifest_path(output).exists())

        self.source.write_text(labeled * 2)
        systems = process_systems(str(self.source), fmt="ase")
        data = LmdbDataSystem(systems[0], ["H"], batch_size=2)
        self.addCleanup(data.close)
        data.add_data_requirements(
            [DataRequirementItem("energy", 1, atomic=False, must=True)]
        )
        batch = data.get_batch()
        np.testing.assert_array_equal(batch["energy"], [[1.0], [1.0]])
        self.assertEqual(float(batch["find_energy"]), 1.0)

    def test_structure_only_ase_input_requires_opt_in(self) -> None:
        """Explicit structure-only conversion still works with the real reader."""
        with self.assertRaisesRegex(RuntimeError, "no calculator"):
            process_systems(str(self.source), fmt="ase")
        systems = process_systems(str(self.source), fmt="ase", labeled=False)
        data = LmdbDataSystem(systems[0], ["H"], batch_size=1)
        self.addCleanup(data.close)
        data.add_data_requirements(
            [DataRequirementItem("energy", 1, atomic=False, must=False)]
        )
        self.assertEqual(float(data.get_batch()["find_energy"]), 0.0)

    def test_label_modes_do_not_share_cached_outputs(self) -> None:
        """An explicit unlabeled cache cannot satisfy a later labeled read."""
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            unlabeled = process_systems(str(self.source), fmt="extxyz", labeled=False)
            labeled = process_systems(str(self.source), fmt="extxyz")
        self.assertNotEqual(unlabeled, labeled)
        self.assertEqual(_FakeMultiSystems.write_count, 2)

    def test_failed_lmdb_manifest_publication_preserves_the_last_generation(
        self,
    ) -> None:
        """Exercise rollback with dpdata's no-overwrite rule on Windows."""
        from dpdata.formats.deepmd.lmdb import format as lmdb_format

        self.source.write_text(
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=0.0\nH 0 0 0 0 0 0\n"
        )
        with patch.object(lmdb_format, "_IS_WINDOWS", True):
            (original,) = process_systems(str(self.source), fmt="extxyz")
            output = data_conversion._conversion_cache_path(
                self.source, "extxyz", "deepmd/lmdb"
            )
            manifest = data_conversion._conversion_manifest_path(output)
            previous_manifest = manifest.read_bytes()
            self.source.write_text(
                self.source.read_text().replace("energy=0.0", "energy=42.0")
            )
            with patch.object(
                data_conversion,
                "_write_conversion_manifest",
                side_effect=OSError("publication failed"),
            ):
                with self.assertRaisesRegex(OSError, "publication failed"):
                    process_systems(str(self.source), fmt="extxyz")
            self.assertEqual(manifest.read_bytes(), previous_manifest)
            self.assertEqual(list(output.parent.glob("*.lmdb")), [Path(original)])
            (refreshed,) = process_systems(str(self.source), fmt="extxyz")
            self.assertNotEqual(refreshed, original)
        data = LmdbDataSystem(refreshed, ["H"], batch_size=1)
        self.addCleanup(data.close)
        data.add_data_requirements(
            [DataRequirementItem("energy", 1, atomic=False, must=True)]
        )
        np.testing.assert_array_equal(data.get_batch()["energy"], [[42.0]])
        self.assertFalse(list(output.parent.glob("*.tmp")))

    def test_cache_path_changes_with_dpdata_version(self) -> None:
        with patch.object(
            data_conversion.importlib.metadata,
            "version",
            side_effect=["1.1.0", "1.2.0"],
        ):
            first = data_conversion._conversion_cache_path(
                self.source, "extxyz", "deepmd/lmdb"
            )
            second = data_conversion._conversion_cache_path(
                self.source, "extxyz", "deepmd/lmdb"
            )

        self.assertNotEqual(first, second)

    @unittest.skipIf(os.name == "nt", "Windows may not replace an open HDF5 file")
    def test_new_hdf5_reader_sees_refreshed_labels(self) -> None:
        """A new DPPath sees new labels without invalidating an old reader."""
        frame = (
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=1.0\nH 0 0 0 0 0 0\n"
        )
        self.source.write_text(frame)
        options = {"fmt": "extxyz", "out_fmt": "deepmd/hdf5"}
        (system,) = process_systems(str(self.source), **options)
        original = DPPath(system)
        original_energy = original / "set.000" / "energy.npy"
        np.testing.assert_array_equal(original_energy.load_numpy(), [[1.0]])

        self.source.write_text(frame.replace("energy=1.0", "energy=42.0"))
        self.assertEqual(process_systems(str(self.source), **options), [system])
        refreshed = DPPath(system) / "set.000" / "energy.npy"
        np.testing.assert_array_equal(refreshed.load_numpy(), [[42.0]])
        np.testing.assert_array_equal(original_energy.load_numpy(), [[1.0]])
        np.testing.assert_array_equal(
            (original / "set.000" / "energy.npy").load_numpy(), [[1.0]]
        )

    @unittest.skipIf(os.name == "nt", "Windows may not replace an open HDF5 file")
    def test_hdf5_reader_refresh_with_constant_inode(self) -> None:
        """Exercise refresh when stat cannot distinguish HDF5 files by inode."""
        options = {"fmt": "extxyz", "out_fmt": "deepmd/hdf5"}
        output = data_conversion._conversion_cache_path(
            self.source, "extxyz", "deepmd/hdf5"
        ).resolve()
        original_stat = os.stat

        def stat_with_constant_inode(path, *args, **kwargs):
            info = original_stat(path, *args, **kwargs)
            if path != str(output):
                return info
            return types.SimpleNamespace(
                st_mode=info.st_mode,
                st_dev=info.st_dev,
                st_ino=1,
                st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns,
                st_ctime_ns=info.st_ctime_ns,
            )

        frame = (
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=1.0\nH 0 0 0 0 0 0\n"
        )
        self.source.write_text(frame)
        with patch("deepmd.utils.path.os.stat", side_effect=stat_with_constant_inode):
            (system,) = process_systems(str(self.source), **options)
            original = DPPath(system)
            self.source.write_text(frame.replace("energy=1.0", "energy=42.0"))
            self.assertEqual(process_systems(str(self.source), **options), [system])
            refreshed = DPPath(system)

        for path, expected in ((original, 1.0), (refreshed, 42.0)):
            energy = path / "set.000" / "energy.npy"
            np.testing.assert_array_equal(energy.load_numpy(), [[expected]])

    def test_discovery_sees_systems_published_by_another_process(self) -> None:
        """A disk-cache hit must discover the publisher's current systems."""
        metadata = "Properties=species:S:1:pos:R:3:forces:R:3 energy=1.0\n"
        frame = "H 0 0 0 0 0 0\n"
        original = f"1\n{metadata}{frame}"
        self.source.write_text(original)
        options = {"fmt": "extxyz", "out_fmt": "deepmd/npy"}
        seen = process_systems(str(self.source), **options)
        self.assertEqual([Path(path).name for path in seen], ["H1"])

        self.source.write_text(original + f"2\n{metadata}{frame}H 1 0 0 0 0 0\n")
        convert_script = (
            "import json, sys; from deepmd.utils.data_path import process_systems; "
            "print(json.dumps(process_systems(sys.argv[1], fmt='extxyz', "
            "out_fmt='deepmd/npy')))"
        )
        result = subprocess.run(
            [
                sys.executable,
                *(["-S"] if sys.flags.no_site else []),
                "-c",
                convert_script,
                str(self.source),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        published = json.loads(result.stdout)
        self.assertEqual({Path(path).name for path in published}, {"H1", "H2"})
        self.assertCountEqual(process_systems(str(self.source), **options), published)

    def test_restored_sources_invalidate_disk_cache(self) -> None:
        """Restored mtimes must invalidate file and directory conversions."""
        for directory in (False, True):
            for preserve_mtime in (False, True):
                with self.subTest(directory=directory, preserve_mtime=preserve_mtime):
                    source = self.source
                    if directory:
                        source = self.root / "source-dir"
                        child = source / "nested"
                        child.mkdir(parents=True, exist_ok=True)
                        source_file = child / "frame.extxyz"
                    else:
                        source_file = source
                    source_file.write_text("original")
                    with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
                        systems = process_systems(str(source), fmt="extxyz")
                        before = _FakeMultiSystems.write_count
                        stat = source_file.stat()
                        source_file.write_text("restored")  # Same byte count.
                        mtime = stat.st_mtime_ns - (
                            0 if preserve_mtime else 86400 * 10**9
                        )
                        os.utime(source_file, ns=(stat.st_atime_ns, mtime))
                        refreshed = process_systems(str(source), fmt="extxyz")
                        self.assertNotEqual(refreshed, systems)
                        self.assertEqual(_FakeMultiSystems.write_count, before + 1)
                        self.assertEqual(
                            process_systems(str(source), fmt="extxyz"), refreshed
                        )
                        self.assertEqual(_FakeMultiSystems.write_count, before + 1)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires named pipes")
    def test_source_signature_does_not_open_special_files(self) -> None:
        """A FIFO, even through a symlink, must not block source discovery."""
        source = self.root / "pipe-tree"
        source.mkdir()
        pipe = source / "events.pipe"
        os.mkfifo(pipe)
        (source / "pipe-link").symlink_to(pipe)
        with patch.object(Path, "open", side_effect=AssertionError("opened a pipe")):
            signature = data_conversion._source_signature(
                source, self.root / ".deepmd_dpdata_cache" / "output.lmdb"
            )
        self.assertEqual(len(signature), 64)

    def test_conversion_globs_exclude_cache_artifacts_on_repeat(self) -> None:
        """Broad globs must not turn caches, sidecars or locks into inputs."""
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            first = process_systems(str(self.root), ["data*"], fmt="extxyz")
            second = process_systems(str(self.root), ["data*"], fmt="extxyz")
        self.assertEqual(first, second)
        self.assertEqual(_FakeMultiSystems.write_count, 1)
        self.assertEqual(len(_FakeMultiSystems.load_calls), 1)

    @unittest.skipUnless(os.name == "posix", "requires POSIX ownership")
    def test_conversion_cache_is_private_and_rejects_unsafe_permissions(self) -> None:
        cache = self.root / ".deepmd_dpdata_cache"
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            process_systems(str(self.source), fmt="extxyz")
            self.assertEqual(cache.stat().st_mode & 0o777, 0o700)
            cache.chmod(0o777)
            with self.assertRaisesRegex(PermissionError, "Unsafe dpdata cache"):
                process_systems(str(self.source), fmt="extxyz")

    @unittest.skipUnless(os.name == "posix", "requires POSIX ownership")
    def test_conversion_cache_rejects_foreign_owner(self) -> None:
        cache = self.root / ".deepmd_dpdata_cache"
        cache.mkdir(mode=0o700)
        metadata = types.SimpleNamespace(st_mode=0o40700, st_uid=os.geteuid() + 1)
        with patch.object(Path, "lstat", return_value=metadata):
            with self.assertRaisesRegex(PermissionError, "Unsafe dpdata cache"):
                data_conversion._ensure_private_conversion_cache(cache)

    def test_conversion_cache_rejects_symlink(self) -> None:
        target = self.root / "untrusted-cache"
        target.mkdir(mode=0o700)
        cache = self.root / ".deepmd_dpdata_cache"
        cache.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(PermissionError, "Unsafe dpdata cache"):
            process_systems(str(self.source), fmt="extxyz")
        self.assertFalse(_FakeMultiSystems.load_calls)

    def test_source_signature_tracks_tree_membership_and_excludes_cache(self) -> None:
        """Publishing within the source directory cannot invalidate itself."""
        output = self.root / ".deepmd_dpdata_cache" / "cached.lmdb"
        first = data_conversion._source_signature(self.root, output)
        output.mkdir(parents=True)
        (output / "data.mdb").write_text("cache data")
        self.assertEqual(first, data_conversion._source_signature(self.root, output))
        child = self.root / "new.extxyz"
        child.write_text("new input")
        self.assertNotEqual(first, data_conversion._source_signature(self.root, output))
        child.unlink()
        self.assertEqual(first, data_conversion._source_signature(self.root, output))

    def test_source_signature_tracks_subtrees_with_duplicate_inodes(self) -> None:
        output = self.root / ".deepmd_dpdata_cache" / "cached.lmdb"
        nested = self.root / "systems" / "second" / "input.extxyz"
        nested.parent.mkdir(parents=True)
        nested.write_text("old input")
        original_stat = Path.stat

        def stat_with_constant_inode(path, **kwargs):
            info = original_stat(path, **kwargs)
            if stat.S_ISDIR(info.st_mode) and path.is_relative_to(self.root):
                return types.SimpleNamespace(
                    st_mode=info.st_mode, st_dev=info.st_dev, st_ino=0
                )
            return info

        with patch.object(Path, "stat", stat_with_constant_inode):
            first = data_conversion._source_signature(self.root, output)
            nested.write_text("new input")
            self.assertNotEqual(
                first, data_conversion._source_signature(self.root, output)
            )

    def test_directory_conversion_tracks_dangling_symlinks(self) -> None:
        """Unrelated broken links do not block conversion or hide later changes."""
        source = self.root / "source-tree"
        source.mkdir()
        (source / "frame.extxyz").write_text(self.source.read_text())
        link = source / "optional.extxyz"
        link.symlink_to(self.root / "missing.extxyz")
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            systems = process_systems(str(source), fmt="extxyz")
            self.assertEqual(process_systems(str(source), fmt="extxyz"), systems)
            self.assertEqual(_FakeMultiSystems.write_count, 1)

            # Changing a broken link's destination is a source-tree change.
            link.unlink()
            target = self.root / "target.extxyz"
            link.symlink_to(target)
            process_systems(str(source), fmt="extxyz")
            self.assertEqual(_FakeMultiSystems.write_count, 2)

            # Resolving a formerly broken link must also invalidate the cache.
            target.write_text(self.source.read_text())
            process_systems(str(source), fmt="extxyz")
            self.assertEqual(_FakeMultiSystems.write_count, 3)

    def test_valid_symlink_target_edits_invalidate_conversion(self) -> None:
        """Follow valid links even when target size and mtime are unchanged."""
        source = self.root / "source-tree"
        source.mkdir()
        (source / "frame.extxyz").symlink_to(self.source)
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            process_systems(str(source), fmt="extxyz")
            before = self.source.stat()
            self.source.write_text(self.source.read_text().replace("H 0", "H 1"))
            os.utime(self.source, ns=(before.st_atime_ns, before.st_mtime_ns))
            process_systems(str(source), fmt="extxyz")
            self.assertEqual(_FakeMultiSystems.write_count, 2)

    def test_directory_symlinks_track_edits_retargets_and_cycles(self) -> None:
        """ABACUS-style linked output trees participate in cache freshness."""
        source = self.root / "run"
        source.mkdir()
        targets = [self.root / "out-a", self.root / "out-b"]
        for target in targets:
            target.mkdir()
            (target / "running_scf.log").write_text("energy 0")
        link = source / "OUT.ABACUS"
        link.symlink_to(targets[0], target_is_directory=True)
        # Follow a back edge without recursing forever.
        (targets[0] / "parent").symlink_to(source, target_is_directory=True)
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            process_systems(str(source), fmt="abacus/scf")
            process_systems(str(source), fmt="abacus/scf")
            self.assertEqual(_FakeMultiSystems.write_count, 1)
            child = targets[0] / "running_scf.log"
            before = child.stat()
            child.write_text("energy 42")
            os.utime(child, ns=(before.st_atime_ns, before.st_mtime_ns))
            process_systems(str(source), fmt="abacus/scf")
            self.assertEqual(_FakeMultiSystems.write_count, 2)
            link.unlink()
            link.symlink_to(targets[1], target_is_directory=True)
            process_systems(str(source), fmt="abacus/scf")
            self.assertEqual(_FakeMultiSystems.write_count, 3)

    def test_source_signature_rejects_disappearing_regular_file(self) -> None:
        """Only dangling links may be fingerprinted after followed stat fails."""
        output = self.root / data_conversion._DPDATA_CACHE_DIR / "output.lmdb"
        original_stat = Path.stat

        def stat_after_removal(path: Path, **kwargs: object) -> os.stat_result:
            if path == self.source:
                raise FileNotFoundError("source disappeared")
            return original_stat(path, **kwargs)

        with patch.object(Path, "stat", stat_after_removal):
            with self.assertRaisesRegex(FileNotFoundError, "source disappeared"):
                data_conversion._source_signature(self.root, output)

    def test_source_change_during_conversion_does_not_publish_manifest(self) -> None:
        """A concurrent edit cannot mark a possibly mixed snapshot fresh."""

        def changing_writer(
            source: Path, fmt: str, out_fmt: str, output: Path, *, labeled: bool = True
        ) -> None:
            _write_minimal_lmdb(str(output))
            source.write_text("changed while converting")

        with patch.object(data_conversion, "_write_dpdata_conversion", changing_writer):
            with self.assertRaisesRegex(
                RuntimeError, "input changed during conversion"
            ):
                process_systems(str(self.source), fmt="extxyz")
        output = data_conversion._conversion_cache_path(
            self.source, "extxyz", "deepmd/lmdb"
        )
        self.assertIsNone(data_conversion._current_conversion(self.source, output))
        self.assertFalse(data_conversion._conversion_manifest_path(output).exists())
        self.assertFalse(output.with_suffix(".lmdb.lock").exists())
        self.assertFalse(list(output.parent.glob("*.lmdb")))

    def test_missing_or_invalid_manifest_rebuilds_cache(self) -> None:
        """Legacy and interrupted conversions cannot validate via output mtime."""
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            process_systems(str(self.source), fmt="extxyz")
            output = data_conversion._conversion_cache_path(
                self.source, "extxyz", "deepmd/lmdb"
            )
            manifest = data_conversion._conversion_manifest_path(output)
            for invalid in (
                None,
                "bad json",
                "null",
                "{}",
                '{"generation": "../untrusted.lmdb"}',
            ):
                if invalid is None:
                    manifest.unlink()
                else:
                    manifest.write_text(invalid)
                before = _FakeMultiSystems.write_count
                process_systems(str(self.source), fmt="extxyz")
                self.assertEqual(_FakeMultiSystems.write_count, before + 1)

    def test_auto_format_handles_xyz_headers_and_decode_errors(self) -> None:
        """Probe XYZ headers only when readable, otherwise use the suffix."""
        xyz = self.root / "frame.xyz"
        for header, expected in (
            (b"1\nProperties=species:S:1:pos:R:3\nH 0 0 0\n", "extxyz"),
            (b'1\nLattice="8 0 0 0 8 0 0 0 8"\nH 0 0 0\n', "extxyz"),
            (b"1\nplain comment\nH 0 0 0\n", "xyz"),
            (b"1\n\xff\xfe\n", "xyz"),
        ):
            xyz.write_bytes(header)
            self.assertEqual(
                data_conversion._normalize_dpdata_format("auto", xyz), expected
            )
        with patch.object(Path, "open", side_effect=OSError("unreadable")):
            self.assertEqual(
                data_conversion._normalize_dpdata_format("auto", xyz), "xyz"
            )
        xyz.unlink()
        self.assertEqual(data_conversion._normalize_dpdata_format("auto", xyz), "xyz")
        for name, expected in (
            ("frame.traj", "ase/traj"),
            ("frame.extxyz", "extxyz"),
            ("frame", "auto"),
        ):
            self.assertEqual(
                data_conversion._normalize_dpdata_format("auto", Path(name)), expected
            )
        self.assertEqual(
            data_conversion._normalize_dpdata_format("ase", xyz), "ase/structure"
        )

    def test_lmdb_modifier_fails_before_conversion(self) -> None:
        """Never silently drop modifiers on direct or converted LMDB data."""
        lmdb_path = self.root / "direct.lmdb"
        _write_minimal_lmdb(str(lmdb_path))
        for params in (
            {"systems": str(self.source), "format": "extxyz", "batch_size": 1},
            {"systems": str(lmdb_path), "batch_size": 1},
        ):
            with self.assertRaisesRegex(ValueError, "does not support data modifiers"):
                get_data(params, 0.0, ["H"], object())
        self.assertEqual(_FakeMultiSystems.write_count, 0)

    def test_lmdb_batch_order_respects_shared_training_seed(self) -> None:
        """Shared training seeds preserve reproducible, rank-specific shuffling."""
        lmdb_path = self.root / "seed.lmdb"
        _write_repeated_lmdb(str(lmdb_path), 32)

        def order(seed: list[int]) -> list[list[int]]:
            data_system.dp_random.seed(seed)
            with get_data(
                {"systems": str(lmdb_path), "batch_size": 2}, 0.0, ["H"], None
            ) as data:
                return [list(batch) for batch in data._sampler]

        self.assertEqual(order([0, 42]), order([0, 42]))
        self.assertNotEqual(order([0, 42]), order([0, 43]))
        self.assertNotEqual(order([0, 42]), order([1, 42]))

    def test_lock_owner_liveness_branches(self) -> None:
        """Only same-host process evidence can establish owner liveness."""
        hostname = data_conversion.socket.gethostname()
        self.assertIsNone(
            data_conversion._lock_owner_is_alive({"hostname": "other-host"})
        )
        for payload in ({}, {"pid": None}, {"pid": "invalid"}, {"pid": 0}, {"pid": -1}):
            self.assertIsNone(
                data_conversion._lock_owner_is_alive({"hostname": hostname, **payload})
            )
        payload = {"hostname": hostname, "pid": os.getpid(), "process_start": "123"}
        with patch.object(data_conversion, "os", Mock(wraps=os)) as posix_os:
            posix_os.name = "posix"
            with patch.object(
                data_conversion, "_process_start_time", return_value="123"
            ):
                self.assertTrue(data_conversion._lock_owner_is_alive(payload))
            with patch.object(
                data_conversion, "_process_start_time", return_value="456"
            ):
                self.assertFalse(data_conversion._lock_owner_is_alive(payload))
        for error, expected in (
            (None, None),
            (PermissionError(), None),
            (ProcessLookupError(), False),
        ):
            with (
                patch.object(
                    data_conversion, "os", Mock(wraps=os, name="posix_os")
                ) as posix_os,
                patch.object(data_conversion, "_process_start_time", return_value=None),
                patch.object(data_conversion.os, "kill", side_effect=error),
            ):
                posix_os.name = "posix"
                self.assertEqual(
                    data_conversion._lock_owner_is_alive(payload), expected
                )

    @unittest.skipUnless(os.name == "posix", "POSIX PID liveness fallback")
    def test_waiter_reports_stalled_lock_if_pid_identity_is_unknown(self) -> None:
        """A reused PID without a start token cannot override the lease."""
        lock_path = self.root / "reused-pid.lock"
        lock_path.write_text(
            json.dumps(
                {
                    "hostname": data_conversion.socket.gethostname(),
                    "pid": os.getpid(),
                    "process_start": None,
                }
            )
        )
        last_heartbeat = lock_path.stat().st_mtime
        expired = last_heartbeat + data_conversion._CONVERSION_LOCK_STALE_SECONDS + 1

        with (
            patch.object(data_conversion, "_process_start_time", return_value=None),
            patch.object(
                data_conversion, "time", Mock(wraps=data_conversion.time)
            ) as clock,
        ):
            clock.time.side_effect = [last_heartbeat, expired]
            clock.sleep.side_effect = [
                None,
                AssertionError("wait continued after lease expiry"),
            ]
            with self.assertRaisesRegex(RuntimeError, "Cannot verify the local owner"):
                data_conversion._wait_for_conversion(self.source, self.root, lock_path)

        clock.sleep.assert_called_once()
        self.assertTrue(lock_path.exists())

    def test_windows_lock_recovery_never_signals_the_owner(self) -> None:
        """Even an expired heartbeat does not justify probing or evicting a PID."""
        path = self.root / "windows-owner.lock"
        path.write_text(
            json.dumps({"hostname": data_conversion.socket.gethostname(), "pid": 123})
        )
        with patch.object(data_conversion, "os", Mock(wraps=os)) as windows_os:
            windows_os.name = "nt"
            self.assertFalse(data_conversion._recover_stale_conversion_lock(path))
            expired = (
                data_conversion.time.time()
                - data_conversion._CONVERSION_LOCK_STALE_SECONDS
                - 1
            )
            os.utime(path, (expired, expired))
            with self.assertRaisesRegex(RuntimeError, "Cannot verify the local owner"):
                data_conversion._recover_stale_conversion_lock(path)
            windows_os.kill.assert_not_called()
        self.assertTrue(path.exists())

    def test_stale_lock_recovery_preserves_live_owners_and_successors(self) -> None:
        """An old heartbeat alone cannot evict a known live local owner."""
        path = self.root / "owner.lock"
        for alive, expired, expected in (
            (True, True, False),
            (None, False, False),
            (None, True, True),
            (False, False, True),
        ):
            path.write_text("{}")
            stamp = data_conversion.time.time() - (
                data_conversion._CONVERSION_LOCK_STALE_SECONDS + 1 if expired else 0
            )
            os.utime(path, (stamp, stamp))
            with patch.object(
                data_conversion, "_lock_owner_is_alive", return_value=alive
            ):
                self.assertEqual(
                    data_conversion._recover_stale_conversion_lock(path), expected
                )
            self.assertEqual(path.exists(), not expected)
        path.write_text("{}")
        with (
            patch.object(data_conversion, "_lock_owner_is_alive", return_value=False),
            patch.object(data_conversion, "_same_lock_file", return_value=False),
        ):
            self.assertFalse(data_conversion._recover_stale_conversion_lock(path))
        self.assertTrue(path.exists())

    def test_remote_lock_is_never_evicted_on_stale_heartbeat(self) -> None:
        """A remote heartbeat cached by NFS is not proof that its writer died."""
        path = self.root / "remote.lock"
        path.write_text(json.dumps({"hostname": "other-host", "pid": 123}))
        thirty_seconds_ago = data_conversion.time.time() - 31
        os.utime(path, (thirty_seconds_ago, thirty_seconds_ago))
        self.assertFalse(data_conversion._recover_stale_conversion_lock(path))
        expired = (
            data_conversion.time.time()
            - data_conversion._CONVERSION_LOCK_STALE_SECONDS
            - 1
        )
        os.utime(path, (expired, expired))
        with self.assertRaisesRegex(RuntimeError, "Cannot verify the remote owner"):
            data_conversion._recover_stale_conversion_lock(path)
        self.assertTrue(path.exists())

    def test_lock_initialization_failure_closes_file_and_removes_lock(self) -> None:
        """Metadata, payload or heartbeat failures cannot strand a fresh lock."""
        for target in ("os.fstat", "json.dump", "threading.Thread.start"):
            path = self.root / "init.lock"
            # Isolate owner-file initialization: patching os.fstat must not
            # inject a fault inside filelock's independent OS-lock machinery.
            with (
                patch.object(
                    data_conversion,
                    "_conversion_lock_guard",
                    return_value=nullcontext(),
                ),
                patch(
                    f"deepmd.utils.data_conversion.{target}",
                    side_effect=OSError("init failed"),
                ),
            ):
                with self.assertRaisesRegex(OSError, "init failed"):
                    data_conversion._ConversionLock(path)
                self.assertFalse(path.exists())
            # The cleaned-up owner file permits a fresh initialization.
            owner = data_conversion._ConversionLock(path)
            owner.release()

    def test_dp_test_forwards_conversion_format_from_training_config(self) -> None:
        config_path = self.root / "input.json"
        config_path.write_text("{}")
        config = {
            "training": {
                "training_data": {
                    "systems": "data.extxyz",
                    "format": "extxyz",
                    "out_format": "deepmd/lmdb",
                    "rglob_patterns": ["*.extxyz"],
                    "labeled": False,
                }
            }
        }
        with (
            patch("deepmd.entrypoints.test.j_loader", return_value=config),
            patch(
                "deepmd.entrypoints.test.update_deepmd_input",
                side_effect=lambda value: value,
            ),
            patch(
                "deepmd.entrypoints.test.process_systems",
                side_effect=RuntimeError("stop after routing"),
            ) as process,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop after routing"):
                run_model_test(
                    model="unused.pb",
                    system=None,
                    datafile=None,
                    train_json=str(config_path),
                    numb_test=1,
                    rand_seed=None,
                    shuffle_test=False,
                    detail_file="detail",
                    atomic=False,
                )

        process.assert_called_once_with(
            "data.extxyz",
            patterns=["*.extxyz"],
            root_dir=config_path.parent,
            fmt="extxyz",
            out_fmt="deepmd/lmdb",
            labeled=False,
        )

    def test_long_and_utf8_source_stems_convert_within_name_max(self) -> None:
        """Long legal source stems stay under NAME_MAX including LMDB generations."""
        frame = (
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=1.0\nH 0 0 0 0 0 0\n"
        )
        # 220-byte ASCII stems well above the 189-byte threshold where
        # stem + format + 16-hex digest + 32-hex generation would exceed 255 B.
        long_a = self.root / f"{'a' * 219}1.extxyz"
        long_b = self.root / f"{'a' * 219}2.extxyz"
        long_a.write_text(frame)
        long_b.write_text(frame.replace("energy=1.0", "energy=2.0"))

        (lmdb_a,) = process_systems(str(long_a), fmt="extxyz")
        (lmdb_b,) = process_systems(str(long_b), fmt="extxyz")
        self.assertNotEqual(lmdb_a, lmdb_b)
        for path_str in (lmdb_a, lmdb_b):
            name_bytes = len(Path(path_str).name.encode("utf-8"))
            self.assertLessEqual(name_bytes, 200)

        for path_str, expected_energy in ((lmdb_a, 1.0), (lmdb_b, 2.0)):
            data = LmdbDataSystem(path_str, ["H"], batch_size=1)
            self.addCleanup(data.close)
            data.add_data_requirements(
                [DataRequirementItem("energy", 1, atomic=False, must=True)]
            )
            np.testing.assert_array_equal(
                data.get_batch()["energy"], [[expected_energy]]
            )

        # Multi-byte UTF-8 stem near POSIX 255-byte filename limit (240 + 7 B).
        utf8_source = self.root / f"{'水' * 80}.extxyz"
        utf8_source.write_text(frame)
        (lmdb_utf8,) = process_systems(str(utf8_source), fmt="extxyz")
        self.assertLessEqual(len(Path(lmdb_utf8).name.encode("utf-8")), 200)
        self.assertTrue(is_lmdb(lmdb_utf8))

    def test_partially_labeled_extxyz_does_not_truncate_via_single_system_fallback(
        self,
    ) -> None:
        """Per-frame ValueError in MultiSystems must not fall back to frame 1."""
        labeled = (
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=1.0\nH 0 0 0 0 0 0\n"
        )
        unlabeled = "1\nProperties=species:S:1:pos:R:3:forces:R:3\nH 1 0 0 0 0 0\n"
        for name, fmt in (("partial.extxyz", "extxyz"), ("partial.xyz", "auto")):
            source = self.root / name
            source.write_text(labeled + unlabeled)
            with self.assertRaisesRegex(ValueError, "No energy field"):
                process_systems(str(source), fmt=fmt)
            output = data_conversion._conversion_cache_path(
                source, "extxyz", "deepmd/lmdb"
            )
            self.assertFalse(output.exists())
            self.assertFalse(data_conversion._conversion_manifest_path(output).exists())
            self.assertFalse(list(output.parent.glob(f"{output.stem}*.lmdb")))

    def test_single_system_format_still_converts_without_multisystems_reader(
        self,
    ) -> None:
        """Formats without MultiSystems.from still load through System/LabeledSystem."""
        xyz = self.root / "plain.xyz"
        xyz.write_text("1\nplain comment\nH 0 0 0\n")
        (lmdb_path,) = process_systems(str(xyz), fmt="xyz", labeled=False)
        self.assertTrue(is_lmdb(lmdb_path))
        data = LmdbDataSystem(lmdb_path, ["H"], batch_size=1)
        self.addCleanup(data.close)
        batch = data.get_batch()
        self.assertEqual(batch["coord"].shape, (1, 3))

    def test_heartbeat_avoids_follow_symlinks_when_unsupported(self) -> None:
        """Windows lacks follow_symlinks=False on os.utime; heartbeat must still run."""
        lock_path = self.root / "win.lock"
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        real_utime = os.utime

        def record_utime(*args: object, **kwargs: object) -> None:
            calls.append((args, kwargs))
            real_utime(args[0], args[1])

        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 0.01),
            patch.object(data_conversion.os, "supports_follow_symlinks", set()),
            patch.object(data_conversion.os, "utime", side_effect=record_utime),
        ):
            lock = data_conversion._ConversionLock(lock_path)
            try:
                deadline = data_conversion.time.monotonic() + 2.0
                while not calls and data_conversion.time.monotonic() < deadline:
                    data_conversion.time.sleep(0.01)
            finally:
                lock.release()
        self.assertTrue(calls)
        for _args, kwargs in calls:
            self.assertNotIn("follow_symlinks", kwargs)

    def test_grouped_npy_and_lmdb_match_legacy_dtypes_and_support_add_dict(
        self,
    ) -> None:
        """Mixed-type NPY and LMDB children expose identical dtypes for tf.py_func."""
        npy = self.root / "npy_mixed"
        set0 = npy / "set.000"
        set0.mkdir(parents=True)
        (npy / "type.raw").write_text("0\n")
        (npy / "type_map.raw").write_text("H\n")
        np.save(set0 / "coord.npy", np.zeros((2, 3), dtype=np.float64))
        np.save(
            set0 / "box.npy",
            np.broadcast_to(np.eye(3).reshape(1, 9) * 10.0, (2, 9)).copy(),
        )
        np.save(set0 / "real_atom_types.npy", np.zeros((2, 1), dtype=np.int32))
        np.save(set0 / "energy.npy", np.ones((2, 1), dtype=np.float64))
        np.save(set0 / "force.npy", np.zeros((2, 3), dtype=np.float64))

        lmdb_path = self.root / "grouped.lmdb"
        _write_minimal_lmdb(str(lmdb_path))

        grouped = get_data(
            {"systems": [str(npy), str(lmdb_path)], "batch_size": 1},
            4.0,
            ["H"],
            None,
        )
        self.addCleanup(data_system.close_data_systems, grouped)
        grouped.add_dict(
            {
                "energy": DataRequirementItem("energy", 1, atomic=False).dict,
                "force": DataRequirementItem("force", 3, atomic=True).dict,
            }
        )
        npy_batch = grouped.children[0].get_batch()
        lmdb_batch = grouped.children[1].get_batch()
        self.assertEqual(set(npy_batch), set(lmdb_batch))
        for key in npy_batch:
            self.assertEqual(
                np.asarray(npy_batch[key]).dtype,
                np.asarray(lmdb_batch[key]).dtype,
                f"dtype mismatch for key {key!r}",
            )

    def test_get_neighbor_stat_data_validates_lmdb_before_conversion(self) -> None:
        """Invalid LMDB neighbor-stat configs must fail before dpdata writes cache."""
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            with self.assertRaisesRegex(ValueError, "model/type_map"):
                data_system.get_neighbor_stat_data(
                    {"systems": str(self.source), "format": "extxyz"}, None
                )
            with self.assertRaisesRegex(ValueError, "sys_probs"):
                data_system.get_neighbor_stat_data(
                    {
                        "systems": str(self.source),
                        "format": "extxyz",
                        "sys_probs": [1.0],
                    },
                    ["H"],
                )
        self.assertEqual(_FakeMultiSystems.write_count, 0)

    def test_lmdb_cleanup_and_auto_prob_validation(self) -> None:
        """LMDB handles close on close(), init error, and dp test errors."""
        from deepmd.dpmodel.utils import (
            lmdb_data,
        )
        from deepmd.dpmodel.utils.lmdb_data_system import (
            LmdbDataSystem as DpmodelLmdbDataSystem,
        )

        # Convert via dpdata so system_info / frame_system_ids are populated
        # and auto_prob_style validation runs inside __init__.
        frame = (
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=1.0\nH 0 0 0 0 0 0\n"
        )
        self.source.write_text(frame)
        (lmdb_path,) = process_systems(str(self.source), fmt="extxyz")
        resolved = os.path.realpath(lmdb_path)

        # compute_block_targets rejects malformed prefixes and negative weights
        # on blocks emptied by filtering.
        with self.assertRaisesRegex(RuntimeError, "Unknown auto prob style"):
            lmdb_data.compute_block_targets("prob_sys_size_typo", 2, [2, 2])
        with self.assertRaisesRegex(ValueError, "no less than 0"):
            lmdb_data.compute_block_targets("prob_sys_size;0:1:-1;1:2:1", 2, [0, 2])

        # Failed __init__ releases LMDB env refcount cleanly.
        with self.assertRaisesRegex(RuntimeError, "Unknown auto prob style"):
            LmdbDataSystem(lmdb_path, ["H"], auto_prob_style="prob_sys_size_typo")
        self.assertNotIn(resolved, lmdb_data._ENV_CACHE)

        with self.assertRaisesRegex(RuntimeError, "Unknown auto prob style"):
            DpmodelLmdbDataSystem(
                lmdb_path, ["H"], auto_prob_style="prob_sys_size_typo"
            )
        self.assertNotIn(resolved, lmdb_data._ENV_CACHE)

        # dpmodel LmdbDataSystem.close() closes lazy _test_data and prevents reopen.
        ds = DpmodelLmdbDataSystem(lmdb_path, ["H"], batch_size=1, num_workers=0)
        self.assertTrue(ds.data_systems)
        self.assertIn(resolved, lmdb_data._ENV_CACHE)
        ds.close()
        self.assertNotIn(resolved, lmdb_data._ENV_CACHE)
        self.assertEqual(ds.data_systems, [])
        self.assertNotIn(resolved, lmdb_data._ENV_CACHE)

        # dp test closes LmdbTestData even when tester.run raises.
        fake_dp = types.SimpleNamespace(get_type_map=lambda: ["H"])
        fake_tester = types.SimpleNamespace(
            run=Mock(side_effect=RuntimeError("test failed"))
        )
        with (
            patch("deepmd.entrypoints.test.DeepEval", return_value=fake_dp),
            patch("deepmd.entrypoints.test.build_tester", return_value=fake_tester),
            self.assertRaisesRegex(RuntimeError, "test failed"),
        ):
            run_model_test(
                model="unused.pb",
                system=lmdb_path,
                datafile=None,
                train_json=None,
                numb_test=1,
                rand_seed=None,
                shuffle_test=False,
                detail_file=None,
                atomic=False,
            )
        self.assertNotIn(resolved, lmdb_data._ENV_CACHE)

    def test_source_signature_content_hash_and_limit_boundary(self) -> None:
        """Content hashing detects edits when stat metadata is unchanged."""
        limit = data_conversion._DPDATA_SOURCE_HASH_LIMIT
        output = self.root / data_conversion._DPDATA_CACHE_DIR / "output.lmdb"
        target = self.root / "payload.bin"
        original_stat = Path.stat

        def run_with_frozen_stat(
            size: int, first: bytes, second: bytes
        ) -> tuple[str, str]:
            target.write_bytes(first)
            real = original_stat(target)
            frozen = types.SimpleNamespace(
                st_mode=real.st_mode,
                st_size=size,
                st_mtime_ns=real.st_mtime_ns,
                st_ctime_ns=real.st_ctime_ns,
            )

            def patched_stat(path: Path, **kwargs: object) -> object:
                if path == target:
                    return frozen
                return original_stat(path, **kwargs)

            with patch.object(Path, "stat", patched_stat):
                sig_before = data_conversion._source_signature(target, output)
                target.write_bytes(second)
                sig_after = data_conversion._source_signature(target, output)
            return sig_before, sig_after

        # Small file below the limit: identical stat, different bytes -> changes.
        sig_a, sig_b = run_with_frozen_stat(16, b"a" * 16, b"a" * 15 + b"b")
        self.assertNotEqual(sig_a, sig_b)

        # Exactly at the 1 MiB limit: changing the final byte must change the hash.
        sig_a, sig_b = run_with_frozen_stat(
            limit, b"a" * limit, b"a" * (limit - 1) + b"b"
        )
        self.assertNotEqual(sig_a, sig_b)

        # Just above the 1 MiB limit: content hashing is skipped for large files.
        sig_a, sig_b = run_with_frozen_stat(
            limit + 1, b"a" * (limit + 1), b"b" * (limit + 1)
        )
        self.assertEqual(sig_a, sig_b)

        # Bounded read when a concurrent writer grows a file past the limit:
        # byte at index `limit` is within the `limit + 1` read, while byte at
        # index `limit + 1` is beyond the bound.
        sig_a, sig_b = run_with_frozen_stat(
            limit, b"a" * (limit + 8), b"a" * limit + b"X" + b"a" * 7
        )
        self.assertNotEqual(sig_a, sig_b)
        sig_a, sig_b = run_with_frozen_stat(
            limit, b"a" * (limit + 8), b"a" * (limit + 1) + b"X" + b"a" * 6
        )
        self.assertEqual(sig_a, sig_b)

    def test_conversion_lock_heartbeat_and_release_do_not_hang_on_held_guard(
        self,
    ) -> None:
        """Stalled guard locks must not hang release() or wedge subsequent waiters."""
        lock_path = self.root / "stalled.lock"
        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 0.02),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS", 0.05
            ),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_RELEASE_TIMEOUT_SECONDS", 0.1
            ),
        ):
            lock = data_conversion._ConversionLock(lock_path)
            guard_acquired = data_conversion.threading.Event()
            release_guard = data_conversion.threading.Event()

            def hold_guard() -> None:
                with data_conversion._conversion_lock_guard(lock_path):
                    guard_acquired.set()
                    release_guard.wait(5.0)

            holder = data_conversion.threading.Thread(target=hold_guard, daemon=True)
            holder.start()
            try:
                self.assertTrue(guard_acquired.wait(2.0))
                # A transient guard timeout while converting must not permanently
                # kill the heartbeat thread.
                data_conversion.time.sleep(0.1)
                self.assertTrue(lock._thread.is_alive())

                # release() returns promptly within the bounded timeout and
                # schedules deferred cleanup.
                start = data_conversion.time.monotonic()
                lock.release()
                self.assertLess(data_conversion.time.monotonic() - start, 2.0)
                self.assertFalse(lock._thread.is_alive())
                self.assertTrue(lock_path.exists())
            finally:
                release_guard.set()
                holder.join(timeout=2.0)

            # Without manually unlinking lock_path and with our PID still alive,
            # a waiter completes once the guard clears and can acquire a fresh lock.
            self.assertIsNone(
                data_conversion._wait_for_conversion(self.source, self.root, lock_path)
            )
            if lock._deferred_thread is not None:
                lock._deferred_thread.join(timeout=2.0)
            self.assertFalse(lock_path.exists())
            fresh = data_conversion._ConversionLock(lock_path)
            fresh.release()
            self.assertFalse(lock_path.exists())

            # Even if the heartbeat thread is stalled in os.utime while holding
            # the guard, release() returns promptly and the heartbeat unlinks
            # the lock once os.utime finishes without manual cleanup.
            entered = data_conversion.threading.Event()
            unblock = data_conversion.threading.Event()
            original_utime = os.utime

            def stalled_utime(*args: object, **kwargs: object) -> None:
                entered.set()
                unblock.wait(5.0)
                original_utime(args[0], args[1])

            with patch.object(data_conversion.os, "utime", side_effect=stalled_utime):
                lock2 = data_conversion._ConversionLock(lock_path)
                try:
                    self.assertTrue(entered.wait(2.0))
                    start = data_conversion.time.monotonic()
                    lock2.release()
                    self.assertLess(data_conversion.time.monotonic() - start, 2.0)
                finally:
                    unblock.set()
                    lock2._thread.join(timeout=2.0)
                    if lock2._deferred_thread is not None:
                        lock2._deferred_thread.join(timeout=2.0)
            self.assertFalse(lock_path.exists())

            # Deferred cleanup must never unlink a successor's lock even if the
            # underlying filesystem reuses the exact same inode.
            lock3 = data_conversion._ConversionLock(lock_path)
            guard_acquired2 = data_conversion.threading.Event()
            release_guard2 = data_conversion.threading.Event()

            def hold_guard_and_replace() -> None:
                with data_conversion._conversion_lock_guard(lock_path):
                    guard_acquired2.set()
                    release_guard2.wait(5.0)

            holder2 = data_conversion.threading.Thread(
                target=hold_guard_and_replace, daemon=True
            )
            holder2.start()
            try:
                self.assertTrue(guard_acquired2.wait(2.0))
                lock3.release()
                # Rewrite the same inode in place with a successor token.
                successor_payload = {
                    "hostname": data_conversion.socket.gethostname(),
                    "pid": os.getpid(),
                    "process_start": data_conversion._process_start_time(os.getpid()),
                    "created": data_conversion.time.time(),
                    "token": "successor-token",
                }
                lock_path.write_text(json.dumps(successor_payload))
            finally:
                release_guard2.set()
                holder2.join(timeout=2.0)
            if lock3._deferred_thread is not None:
                lock3._deferred_thread.join(timeout=2.0)
            self.assertTrue(lock_path.exists())
            self.assertEqual(
                json.loads(lock_path.read_text())["token"], "successor-token"
            )
            lock_path.unlink(missing_ok=True)

    def test_heartbeat_survives_transient_oserror(self) -> None:
        """A transient OSError during os.utime must not kill the heartbeat."""
        lock_path = self.root / "transient-oserror.lock"
        calls = 0
        succeeded = data_conversion.threading.Event()
        original_utime = os.utime

        def flaky_utime(*args: object, **kwargs: object) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("transient NFS hiccup")
            original_utime(args[0], args[1])
            succeeded.set()

        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 0.02),
            patch.object(data_conversion.os, "utime", side_effect=flaky_utime),
        ):
            lock = data_conversion._ConversionLock(lock_path)
            try:
                self.assertTrue(succeeded.wait(2.0))
                self.assertTrue(lock._thread.is_alive())
            finally:
                lock.release()
        self.assertFalse(lock_path.exists())

    def test_release_retries_inconclusive_read_and_unlink_without_evicting_successor(
        self,
    ) -> None:
        """Inconclusive read/unlink errors retry and never unlink a successor."""
        lock_path = self.root / "flaky-release.lock"
        original_read_text = Path.read_text
        original_unlink = Path.unlink

        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 5.0),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS", 0.05
            ),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_RELEASE_TIMEOUT_SECONDS", 0.5
            ),
            patch.object(data_conversion, "_CONVERSION_LOCK_RETRY_SECONDS", 0.01),
        ):
            # 1) One-shot payload read error during direct release() retries
            # instead of falsely treating the lock as replaced and stranding it.
            read_calls = 0

            def flaky_read_once(path: Path, *args: object, **kwargs: object) -> str:
                nonlocal read_calls
                if path == lock_path:
                    read_calls += 1
                    if read_calls == 1:
                        raise OSError("transient read error")
                return original_read_text(path, *args, **kwargs)

            lock = data_conversion._ConversionLock(lock_path)
            with patch.object(Path, "read_text", flaky_read_once):
                lock.release()
            self.assertGreaterEqual(read_calls, 2)
            self.assertIsNone(
                data_conversion._wait_for_conversion(self.source, self.root, lock_path)
            )
            self.assertFalse(lock_path.exists())

            # 2) One-shot unlink error during direct release() retries and
            # allows a real waiter to proceed.
            unlink_calls = 0

            def flaky_unlink_once(path: Path, *args: object, **kwargs: object) -> None:
                nonlocal unlink_calls
                if path == lock_path:
                    unlink_calls += 1
                    if unlink_calls == 1:
                        raise OSError("transient unlink error")
                return original_unlink(path, *args, **kwargs)

            lock2 = data_conversion._ConversionLock(lock_path)
            with patch.object(Path, "unlink", flaky_unlink_once):
                lock2.release()
            self.assertGreaterEqual(unlink_calls, 2)
            self.assertIsNone(
                data_conversion._wait_for_conversion(self.source, self.root, lock_path)
            )
            self.assertFalse(lock_path.exists())

            # 3) An inconclusive read error followed by a same-inode successor
            # replacement must retry, recognize the successor token, and leave
            # the successor's lock intact while retiring our own token.
            lock3 = data_conversion._ConversionLock(lock_path)
            replaced = False

            def read_error_then_successor(
                path: Path, *args: object, **kwargs: object
            ) -> str:
                nonlocal replaced
                if path == lock_path and not replaced:
                    replaced = True
                    successor_payload = {
                        "hostname": data_conversion.socket.gethostname(),
                        "pid": os.getpid(),
                        "process_start": data_conversion._process_start_time(
                            os.getpid()
                        ),
                        "created": data_conversion.time.time(),
                        "token": "successor-after-inconclusive-read",
                    }
                    path.write_text(json.dumps(successor_payload))
                    raise OSError("transient read before successor")
                return original_read_text(path, *args, **kwargs)

            with patch.object(Path, "read_text", read_error_then_successor):
                lock3.release()
            if lock3._deferred_thread is not None:
                lock3._deferred_thread.join(timeout=2.0)
            self.assertTrue(replaced)
            self.assertTrue(lock_path.exists())
            self.assertEqual(
                json.loads(lock_path.read_text())["token"],
                "successor-after-inconclusive-read",
            )
            with data_conversion._RETIRED_LOCK_TOKENS_LOCK:
                self.assertNotIn(lock3._token, data_conversion._RETIRED_LOCK_TOKENS)
            lock_path.unlink(missing_ok=True)

        # 4) Heartbeat also survives a one-shot ownership read OSError.
        hb_reads = 0
        hb_succeeded = data_conversion.threading.Event()
        original_utime = os.utime

        def flaky_hb_read(path: Path, *args: object, **kwargs: object) -> str:
            nonlocal hb_reads
            if path == lock_path:
                hb_reads += 1
                if hb_reads == 1:
                    raise OSError("transient heartbeat read error")
            return original_read_text(path, *args, **kwargs)

        def record_utime(*args: object, **kwargs: object) -> None:
            original_utime(args[0], args[1])
            hb_succeeded.set()

        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 0.02),
            patch.object(Path, "read_text", flaky_hb_read),
            patch.object(data_conversion.os, "utime", side_effect=record_utime),
        ):
            lock4 = data_conversion._ConversionLock(lock_path)
            try:
                self.assertTrue(hb_succeeded.wait(2.0))
                self.assertGreaterEqual(hb_reads, 2)
                self.assertTrue(lock4._thread.is_alive())
            finally:
                lock4.release()
        self.assertFalse(lock_path.exists())

    def test_release_timeout_stays_bounded_when_ownership_io_stalls(self) -> None:
        """Stalled ownership I/O in heartbeat cleanup must not block release()."""
        lock_path = self.root / "stalled-ownership-io.lock"
        utime_entered = data_conversion.threading.Event()
        utime_unblock = data_conversion.threading.Event()
        ownership_io_entered = data_conversion.threading.Event()
        ownership_io_unblock = data_conversion.threading.Event()
        original_utime = os.utime
        original_read_text = Path.read_text

        with (
            patch.object(data_conversion, "_CONVERSION_LOCK_HEARTBEAT_SECONDS", 0.02),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_GUARD_TIMEOUT_SECONDS", 0.05
            ),
            patch.object(
                data_conversion, "_CONVERSION_LOCK_RELEASE_TIMEOUT_SECONDS", 0.1
            ),
            patch.object(data_conversion, "_CONVERSION_LOCK_RETRY_SECONDS", 0.01),
        ):
            lock_holder: list[data_conversion._ConversionLock] = []

            def paused_utime(*args: object, **kwargs: object) -> None:
                utime_entered.set()
                utime_unblock.wait(5.0)
                original_utime(args[0], args[1])

            def stalled_read_text(path: Path, *args: object, **kwargs: object) -> str:
                if (
                    path == lock_path
                    and lock_holder
                    and lock_holder[0]._stop.is_set()
                    and not ownership_io_entered.is_set()
                ):
                    # Heartbeat has seen _stop and entered _unlink_owned_under_guard;
                    # stall its ownership read while it holds the OS guard.
                    ownership_io_entered.set()
                    ownership_io_unblock.wait(5.0)
                return original_read_text(path, *args, **kwargs)

            with (
                patch.object(data_conversion.os, "utime", side_effect=paused_utime),
                patch.object(Path, "read_text", stalled_read_text),
            ):
                lock = data_conversion._ConversionLock(lock_path)
                lock_holder.append(lock)

                def release_utime_once_stopping() -> None:
                    while not lock._stop.is_set():
                        data_conversion.time.sleep(0.005)
                    utime_unblock.set()

                trigger = data_conversion.threading.Thread(
                    target=release_utime_once_stopping, daemon=True
                )
                trigger.start()
                try:
                    self.assertTrue(utime_entered.wait(2.0))
                    start = data_conversion.time.monotonic()
                    lock.release()
                    elapsed = data_conversion.time.monotonic() - start
                    # Heartbeat was actively stalled in ownership I/O, yet
                    # release() still returned within its bounded timeout
                    # instead of blocking on _cleanup_lock.
                    self.assertTrue(ownership_io_entered.is_set())
                    self.assertFalse(ownership_io_unblock.is_set())
                    self.assertLess(elapsed, 2.0)
                    with data_conversion._RETIRED_LOCK_TOKENS_LOCK:
                        self.assertIn(lock._token, data_conversion._RETIRED_LOCK_TOKENS)
                finally:
                    utime_unblock.set()
                    ownership_io_unblock.set()
                    trigger.join(timeout=2.0)
                    lock._thread.join(timeout=2.0)
                    if lock._deferred_thread is not None:
                        lock._deferred_thread.join(timeout=2.0)

            self.assertFalse(lock_path.exists())
            with data_conversion._RETIRED_LOCK_TOKENS_LOCK:
                self.assertNotIn(lock._token, data_conversion._RETIRED_LOCK_TOKENS)
            fresh = data_conversion._ConversionLock(lock_path)
            fresh.release()
            self.assertFalse(lock_path.exists())

    def test_zombie_linux_lock_owner_is_recovered(self) -> None:
        """An unreaped Linux zombie process must be treated as dead, not alive."""
        lock_path = self.root / "zombie.lock"
        payload = {
            "hostname": data_conversion.socket.gethostname(),
            "pid": os.getpid(),
            "process_start": "99999",
            "token": "zombie-token",
        }
        lock_path.write_text(json.dumps(payload))
        with (
            patch.object(data_conversion, "os", Mock(wraps=os)) as posix_os,
            patch.object(
                data_conversion, "_read_proc_stat", return_value=("Z", "99999")
            ),
        ):
            posix_os.name = "posix"
            self.assertFalse(data_conversion._lock_owner_is_alive(payload))
            self.assertTrue(data_conversion._recover_stale_conversion_lock(lock_path))
        self.assertFalse(lock_path.exists())

    def test_directory_multisystems_format_converts_single_file(self) -> None:
        """Directory-based MultiSystems formats (e.g. vasp/outcar) work on files."""
        source = self.root / "OUTCAR"
        source.write_text("dummy outcar\n")

        class FakeFormatBase:
            class MultiModes:
                NotImplemented = 0
                Directory = 1

            MultiMode = MultiModes.NotImplemented

            def from_multi_systems(self, directory: str, **kwargs: object) -> list[str]:
                raise NotImplementedError

            @classmethod
            def get_formats(cls) -> dict[str, type]:
                return {
                    "vasp/outcar": FakeOutcarFormat,
                    "dir_only": FakeDirOnlyFormat,
                }

        class FakeOutcarFormat(FakeFormatBase):
            def from_multi_systems(self, directory: str, **kwargs: object) -> list[str]:
                # Mirrors dpdata>=1.1 VASPOutcarFormat using os.walk(directory),
                # which yields nothing without raising on a regular file.
                return []

        class FakeDirOnlyFormat(FakeFormatBase):
            MultiMode = FakeFormatBase.MultiModes.Directory

        single_calls: list[tuple[str, str, bool]] = []

        class FakeSystem:
            def __init__(self, path: str, fmt: str = "auto") -> None:
                single_calls.append((path, fmt, False))

        class FakeLabeledSystem:
            def __init__(self, path: str, fmt: str = "auto") -> None:
                single_calls.append((path, fmt, True))

        class FakeMultiSystems:
            def __init__(self, *systems: object) -> None:
                self._systems = list(systems)

            def load_systems_from_file(
                self, path: str, fmt: str, labeled: bool = True
            ) -> None:
                # Simulate os.walk returning nothing for vasp/outcar on a file.
                if fmt == "dir_only":
                    raise AssertionError(
                        "Directory-only format should bypass MultiSystems"
                    )

            def __len__(self) -> int:
                return len(self._systems)

            def get_nframes(self) -> int:
                return len(self._systems)

            def to(self, out_fmt: str, output: str) -> None:
                out = Path(output)
                out.mkdir(parents=True, exist_ok=True)
                (out / "data.mdb").write_bytes(b"ok")

        fake_dpdata = types.SimpleNamespace(
            format=types.SimpleNamespace(Format=FakeFormatBase),
            MultiSystems=FakeMultiSystems,
            LabeledSystem=FakeLabeledSystem,
            System=FakeSystem,
        )
        with patch.dict(sys.modules, {"dpdata": fake_dpdata}):
            out_outcar = self.root / "outcar.lmdb"
            data_conversion._write_dpdata_conversion(
                source, "vasp/outcar", "deepmd/lmdb", out_outcar, labeled=True
            )
            self.assertTrue((out_outcar / "data.mdb").is_file())

            out_dir_only = self.root / "dir_only.lmdb"
            data_conversion._write_dpdata_conversion(
                source, "dir_only", "deepmd/lmdb", out_dir_only, labeled=False
            )
            self.assertTrue((out_dir_only / "data.mdb").is_file())

        self.assertEqual(
            single_calls,
            [(str(source), "vasp/outcar", True), (str(source), "dir_only", False)],
        )

    def test_hash_in_source_stem_converts_to_hdf5(self) -> None:
        """A '#' character in the source filename must not break HDF5 discovery."""
        source = self.root / "sample#1.extxyz"
        source.write_text("dummy\n")
        cache_path = data_conversion._conversion_cache_path(
            source, "extxyz", "deepmd/hdf5"
        )
        self.assertNotIn("#", cache_path.name)
        with patch.dict(sys.modules, {"dpdata": self.fake_dpdata}):
            systems = process_systems(str(source), fmt="extxyz", out_fmt="deepmd/hdf5")
        self.assertEqual(len(systems), 1)
        self.assertNotIn("#", Path(systems[0].split("#")[0]).name)

    def test_lmdb_add_and_add_dict_preserve_source_policy_and_special_shape(
        self,
    ) -> None:
        """LmdbDataSystem.add/add_dict must forward source_policy and special_shape."""
        lmdb_path = self.root / "policy.lmdb"
        _write_minimal_lmdb(str(lmdb_path))
        data = LmdbDataSystem(str(lmdb_path), ["H"], batch_size=1, seed=0)
        self.addCleanup(data_system.close_data_systems, data)
        data.add_dict(
            {
                "atom_pref": DataRequirementItem(
                    "atom_pref",
                    1,
                    atomic=True,
                    default=1.0,
                    source_policy="default",
                ).dict
            }
        )
        self.assertEqual(data.get_data_dict()["atom_pref"]["source_policy"], "default")
        self.assertNotIn("atom_pref", data._reader.availability_keys)
        data.add(
            "hessian",
            9,
            atomic=False,
            must=False,
            special_shape="hessian",
            source_policy="tracked",
        )
        self.assertEqual(
            data._reader._data_requirements["hessian"].special_shape, "hessian"
        )


if __name__ == "__main__":
    unittest.main()
