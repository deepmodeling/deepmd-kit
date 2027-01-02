# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
    map_stat_sampler,
)
from deepmd.train.prepare.samples import (
    make_stat_input,
    make_stat_sampler,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
)
from deepmd.train.progress.sampling import (
    collect_training_data_progress,
)
from deepmd.train.sampling.delivery.batch import (
    normalize_batch,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdDataSystem,
)
from deepmd.train.sampling.plan.group import (
    GroupedDataSystem,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
)
from tests.cases.data.paths import (
    EXAMPLES,
    NIO_SINGLE,
    WATER_TRAIN,
)
from tests.cases.sources.lmdb import (
    _array,
    _create_lmdb,
    incomplete_atomic_labels,
    training_frame,
    water_frame,
    write_mixed_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)


def _check_unavailable_energy(path: str, *, batch_size: int, filtered: bool) -> None:
    extra = []
    if filtered:
        extra.append(
            DataRequirementItem("pair_margin", 1, default=1.0, source_policy="derived")
        )
    options = {"batch_size": batch_size, "num_workers": 0}
    with closing(LmdbDataSystem(path, ["O", "H"], **options)) as data:
        data.add_data_requirements(
            [DataRequirementItem("force", 3, atomic=True), *extra]
        )
        optional = make_stat_input(data, 1, filter_enabled=filtered)
        if filtered:
            assert "energy" not in optional[0] and "find_energy" not in optional[0]
        assert compute_output_stats(optional, 2, "energy") == ({}, {})

    with closing(LmdbDataSystem(path, ["O", "H"], **options)) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1), *extra])
        required = make_stat_input(data, 1, filter_enabled=filtered)
        with pytest.raises(
            RuntimeError, match="No available labels for output 'energy'"
        ):
            compute_output_stats(required, 2, "energy")


@pytest.mark.cpu_ci
def test_unavailable_bias_labels(tmp_path: Path) -> None:
    """Only a declared output requires a search for missing labels."""
    path = _create_lmdb(str(tmp_path / "labels.lmdb"), nframes=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i in range(2):
            frame = water_frame(seed=i)
            frame["find_energy"] = 0.0
            txn.put(format(i, "012d").encode(), msgpack.packb(frame, use_bin_type=True))

    _check_unavailable_energy(path, batch_size=1, filtered=False)


@pytest.mark.cpu_ci
@pytest.mark.parametrize("batch_size", [1, 2])
def test_incomplete_atomic_bias_column(tmp_path: Path, batch_size: int) -> None:
    """Partial atomic labels leave the frame equations unchanged across batch sizes."""
    path = incomplete_atomic_labels(tmp_path)
    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size=batch_size, num_workers=0)
    ) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1)])
        bias, _ = compute_output_stats(make_stat_input(data, 2), 2, "energy")
        np.testing.assert_allclose(bias["energy"].sum(), 3.0)


@pytest.mark.cpu_ci
@pytest.mark.parametrize("batch_size", [1, 2, 3, 4])
def test_optional_energy_across_stat_batches(tmp_path: Path, batch_size: int) -> None:
    """Fit the measured zero and the seven, excluding missing and masked rows."""
    path = _create_lmdb(str(tmp_path / "global.lmdb"), nframes=4, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        zero = water_frame(2)
        zero["energies"] = _array(np.array([0.0]))
        txn.put(b"000000000000", msgpack.packb(zero))
        frame = water_frame(2, seed=1)
        del frame["energies"]
        frame["find_energy"] = 0.0
        txn.put(b"000000000001", msgpack.packb(frame))
        labeled = water_frame(2, seed=2)
        labeled["energies"]["data"] = np.array([7.0]).tobytes()
        labeled["find_energy"] = _array(np.array([1.0]))
        txn.put(b"000000000002", msgpack.packb(labeled))
        masked = water_frame(2, seed=3)
        masked["frame_mask"] = False
        masked["energies"]["data"] = np.array([27.0]).tobytes()
        txn.put(b"000000000003", msgpack.packb(masked))

    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size=batch_size, num_workers=0)
    ) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1)])
        bias, std = compute_output_stats(make_stat_input(data, 4), 2, "energy")
        np.testing.assert_allclose(bias["energy"].sum(), 3.5)
        np.testing.assert_allclose(std["energy"], 3.5)


@pytest.mark.cpu_ci
def test_filtered_bias_labels(tmp_path: Path) -> None:
    """The retained rows determine whether an optional energy is observed."""
    path = _create_lmdb(str(tmp_path / "filtered.lmdb"), nframes=2, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, distance in enumerate((0.5, 2.0)):
            frame = water_frame(2, seed=index)
            frame["coords"]["data"] = np.array([[0, 0, 0], [distance, 0, 0]]).tobytes()
            frame["find_energy"] = float(index == 0)
            txn.put(format(index, "012d").encode(), msgpack.packb(frame))

    _check_unavailable_energy(path, batch_size=2, filtered=True)


@pytest.mark.cpu_ci
class TestLmdbTrainingData(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        self.lmdb_path = os.path.join(self.tmpdir, "test.lmdb")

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


def _samples(
    paths: list[Path],
    type_map: list[str],
    *extra: DataRequirementItem,
) -> list[dict]:
    systems = [str(path) for path in paths]
    requirements = [
        DataRequirementItem("energy", 1, high_prec=True),
        DataRequirementItem("force", 3, atomic=True),
        *extra,
    ]
    data = DeepmdDataSystem(systems, batch_size=1, type_map=type_map)
    data.add_data_requirements(requirements)
    samples = make_stat_input(data, 2)
    assert len(samples) == len(systems)
    for row in samples:
        nf, nloc = row["atype"].shape
        assert row["box"].shape == (nf, 9)
        assert row["natoms"].shape == (nf, 2 + len(type_map))
        assert row["coord"].shape == (nf, nloc * 3)
        for field in requirements:
            width = field.ndof * nloc if field.atomic else field.ndof
            assert row[field.key].shape == (nf, width)
    return samples


@pytest.fixture
def sparse_sources(tmp_path: Path) -> tuple[str, str]:
    """Store two labeled energies after three force-only frames in each format."""
    lmdb_path = _create_lmdb(str(tmp_path / "frames.lmdb"), nframes=5, natoms=2)
    sets = []
    with lmdb.open(lmdb_path) as db, db.begin(write=True) as txn:
        metadata = msgpack.unpackb(txn.get(b"__metadata__"))
        metadata["frame_system_ids"] = [0, 1, 0, 1, 0]
        txn.put(b"__metadata__", msgpack.packb(metadata))
        for index, ids in enumerate((np.arange(3), np.arange(3, 5))):
            coord = np.arange(6.0) + ids[:, None]
            values = {
                "coord": coord,
                "box": np.tile(np.eye(3).ravel() * 10, (len(ids), 1)),
                "force": coord * 2,
            }
            if index:
                values["energy"] = np.array([0.0, 8.0])
                values["atom_ener"] = np.array([[2.0, -2.0], [6.0, 2.0]])
            sets.append(values)
            for i, frame_id in enumerate(ids):
                frame = water_frame(2)
                if "atom_ener" in values:
                    frame["atom_ener"] = {
                        "type": "<f8",
                        "data": values["atom_ener"][i].tobytes(),
                    }
                for field, key in (
                    ("coords", "coord"),
                    ("forces", "force"),
                    ("energies", "energy"),
                ):
                    if key in values:
                        frame[field]["data"] = values[key][i].tobytes()
                    else:
                        del frame[field]
                txn.put(f"{frame_id:012d}".encode(), msgpack.packb(frame))

    types = np.array([0, 1])
    return (
        write_system(tmp_path / "data", types, sets),
        lmdb_path,
    )


def _datasets(
    paths: tuple[str, str], labels: list[DataRequirementItem], batch_size: int = 2
) -> GroupedDataSystem:
    types = ["O", "H"]
    sources = [
        DeepmdDataSystem([paths[0]], batch_size, type_map=types),
        LmdbDataSystem(paths[1], types, batch_size, num_workers=0, seed=4),
    ]
    group = GroupedDataSystem(sources, [0.7, 0.3], seed=8)
    group.add_data_requirements(labels)
    return group


@pytest.mark.usefixtures("preserve_data_rng")
def test_water_parameters(tmp_path: Path) -> None:
    """Only the first ordinary water system supplies frame and atom parameters."""
    source = Path(WATER_TRAIN)
    types = np.loadtxt(source / "type.raw", dtype=np.int32)
    columns = {
        key: np.load(source / "set.000" / f"{key}.npy")[:2]
        for key in ("coord", "box", "energy", "force")
    }
    columns["fparam"] = np.array([[1.0, 2.0], [3.0, 4.0]])
    columns["aparam"] = np.full((2, len(types)), 3.0)
    write_system(tmp_path, types, [columns], type_map=["O", "H"])
    samples = _samples(
        [tmp_path, source],
        ["O", "H"],
        DataRequirementItem("fparam", 2),
        DataRequirementItem("aparam", 1, atomic=True),
    )
    for index, row in enumerate(samples):
        assert row["atype"].shape == (2, 192)
        assert row["find_fparam"] == row["find_aparam"] == (index == 0)
    for key in ("fparam", "aparam"):
        np.testing.assert_array_equal(samples[0][key], columns[key])
        np.testing.assert_array_equal(samples[1][key], 0.0)


@pytest.mark.usefixtures("preserve_data_rng")
def test_mixed_type_counts(tmp_path: Path) -> None:
    """The placeholder type table does not describe either frame."""
    columns = {
        "coord": np.arange(18.0).reshape(2, 9),
        "box": np.tile(np.eye(3).ravel() * 20, (2, 1)),
        "energy": np.array([1.0, 2.0]),
        "real_atom_types": np.array([[0, 0, 1], [0, 1, 1]], dtype=np.int32),
    }
    write_system(tmp_path, np.zeros(3, dtype=int), [columns], type_map=["O", "H"])
    (sample,) = _samples([tmp_path], ["O", "H"])
    order = np.argsort(sample["energy"].ravel())
    np.testing.assert_array_equal(sample["energy"][order, 0], columns["energy"])
    np.testing.assert_array_equal(sample["atype"][order], columns["real_atom_types"])
    np.testing.assert_array_equal(
        sample["real_natoms_vec"][order], [[3, 3, 2, 1], [3, 3, 1, 2]]
    )


@pytest.mark.usefixtures("preserve_data_rng")
def test_spin() -> None:
    """Spin and structural fields retain their values even in a single-frame system."""
    single = Path(NIO_SINGLE)
    samples = _samples(
        [EXAMPLES / "datasets" / "nio" / "train" / "0", single],
        ["Ni", "O"],
        DataRequirementItem("spin", 3, atomic=True, must=True),
    )
    assert [row["spin"].shape[0] for row in samples] == [2, 1]
    types = np.loadtxt(single / "type.raw", dtype=int).reshape(1, -1)
    np.testing.assert_array_equal(samples[1]["atype"], types)
    for key in ("box", "coord", "energy", "force", "spin"):
        expected = np.load(single / "set.000" / f"{key}.npy").reshape(1, -1)
        dtype = np.float64 if key == "energy" else GLOBAL_NP_FLOAT_PRECISION
        np.testing.assert_array_equal(
            samples[1][key], expected.astype(dtype), strict=True
        )


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_cached_energy_label_sources(
    tmp_path: Path, sparse_sources: tuple[str, str], batch_size: int
) -> None:
    """The same dataset supports distinct frame and atomic calibrations."""
    force = DataRequirementItem("force", 3, atomic=True)
    energy = DataRequirementItem("energy", 1)
    atomic = DataRequirementItem("atom_ener", 1, atomic=True)
    for fields, expected, scale in (
        ([force, energy], [2, 2], 4),
        ([force, atomic], [4, 0], 2),
        ([force, energy, atomic], [4, 0], 2),
        ([force], [], None),
    ):
        with closing(_datasets(sparse_sources, fields, batch_size)) as group:
            for i, data in enumerate((*group.children, group)):
                target = tmp_path / f"cache-{i}"
                target.mkdir(exist_ok=True)
                sampler = make_stat_sampler(data, 10, labels=fields)
                if not expected:
                    assert all("energy" not in row for row in sampler())
                    assert compute_output_stats(
                        sampler, 2, "energy", DirectoryCache(target, "r")
                    ) == ({}, {})
                    continue
                if atomic in fields:
                    with pytest.raises(ValueError, match="label sources"):
                        compute_output_stats(
                            sampler,
                            2,
                            "energy",
                            DirectoryCache(target, "r"),
                            atom_exclude_types=[],
                        )
                bias, std = compute_output_stats(
                    sampler, 2, "energy", DirectoryCache(target, "a")
                )
                np.testing.assert_allclose(bias["energy"][:, 0], expected)
                np.testing.assert_allclose(std["energy"], scale)
                cached = StatSampler(
                    lambda: pytest.fail("A matching cache must not sample."),
                    label_keys=sampler.label_keys,
                )
                restored, _ = compute_output_stats(
                    cached,
                    2,
                    "energy",
                    DirectoryCache(target, "r"),
                    atom_exclude_types=[],
                )
                np.testing.assert_array_equal(restored["energy"], bias["energy"])


@pytest.mark.usefixtures("preserve_data_rng")
def test_sparse_sample_weights_and_training_progress(
    sparse_sources: tuple[str, str],
) -> None:
    """An optional tail search must not consume a training frame."""
    labels = [
        DataRequirementItem("force", 3, atomic=True),
        DataRequirementItem("energy", 1),
    ]
    with closing(_datasets(sparse_sources, labels)) as group:
        for source in group.children:
            source.get_batch()
        before = collect_training_data_progress({"training": group})
        for data in (*group.children, group):
            systems = len(group.children) if data is group else 1
            limited = make_stat_input(data, 1)
            with pytest.raises(
                RuntimeError, match="No available labels for output 'energy'"
            ):
                compute_output_stats(limited, 2, "energy")
            sample = make_stat_sampler(data, 1, labels=labels)()
            assert len(sample) == systems
            for row in sample:
                np.testing.assert_array_equal(row["coord"].reshape(2, -1)[:, 0], [0, 1])
                assert row["find_force"] and not row["find_energy"]
            # The first supplemental batch covers frames 2 and 3. Only the
            # measured zero on frame 3 counts. Frame 4 is outside the quota.
            bias, _ = compute_output_stats(sample, 2, "energy")
            np.testing.assert_array_equal(bias["energy"], np.zeros((2, 1)))
            full = make_stat_input(data, 10)
            assert sum(len(row["atype"]) for row in full) == systems * 5
            bias, std = compute_output_stats(full, 2, "energy")
            np.testing.assert_allclose(bias["energy"].sum(), 4.0)
            np.testing.assert_allclose(std["energy"], 4.0)
        assert collect_training_data_progress({"training": group}) == before


@pytest.mark.usefixtures("preserve_data_rng")
def test_indexed_statistics_use_one_budget_per_label_group(
    sparse_sources: tuple[str, str],
) -> None:
    """Only projected signatures divide one slot width into separate budgets."""
    path = sparse_sources[1]
    with lmdb.open(path) as db, db.begin(write=True) as txn:
        metadata = msgpack.unpackb(txn.get(b"__metadata__"))
        metadata["label_availability"] = {
            "version": 1,
            "signatures": [["force"], ["atom_ener", "energy", "force"]],
            "frame_ids": bytes([0, 0, 0, 1, 1]),
        }
        txn.put(b"__metadata__", msgpack.packb(metadata))

    unavailable = Path(sparse_sources[0]).parent / "unavailable"
    too_wide = unavailable.parent / "wide"
    for root, width in ((unavailable, 2), (too_wide, 5)):
        write_system(
            root,
            np.zeros(width, dtype=np.int32),
            [
                {
                    "coord": np.zeros((1, width * 3)),
                    "box": np.eye(3),
                    "numb_copy": np.zeros(1),
                }
            ],
        )
    selection = DataSelection(
        {
            "systems": [str(too_wide), str(unavailable), path, sparse_sources[0]],
            "batch_size": "filter:4",
        }
    )
    with closing(selection.open(["O", "H"])) as data:
        data.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        assert data.get_stat_nsystems() == 3
        data.add_data_requirements([DataRequirementItem("energy", 1)])
        selected = [
            normalize_batch(next(data.iter_stat_batches(i))).selection
            for i in range(1, data.get_stat_nsystems())
        ]
        assert [item.source_index for item in selected] == [2, 2, 3]
        assert [item.frame_indices.tolist() for item in selected] == [
            [0, 1],
            [3, 4],
            [0, 1],
        ]
        sample = make_stat_input(data, 1)
        assert [row["coord"].reshape(2, -1)[:, 0].tolist() for row in sample] == [
            [0, 1],
            [3, 4],
            [0, 1],
        ]
        bias, _ = compute_output_stats(sample, 2, "energy")
        np.testing.assert_allclose(bias["energy"].sum(), 4.0)


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("field", ["energy", "atom_ener"])
def test_invalid_calibration_keeps_original_frame(
    sparse_sources: tuple[str, str], field: str
) -> None:
    """Supplemental and packed labels retain their source across model transforms."""
    source = Path(sparse_sources[0])
    path = source / "set.001" / f"{field}.npy"
    values = np.load(path)
    values[0] = np.nan
    np.save(path, values)
    selection = DataSelection({"systems": [str(source)], "batch_size": 1})
    labels = [DataRequirementItem(field, 1, atomic=field == "atom_ener")]
    with closing(selection.open(["O", "H"])) as data:
        data.add_data_requirements(labels)
        for limit in (1, 5):
            sampler = make_stat_sampler(data, limit, labels=labels)
            with pytest.raises(ValueError, match=f"Non-finite {field}") as error:
                compute_output_stats(map_stat_sampler(sampler, dict.copy), 2, "energy")
            assert f"source 0 ({source}), frame 3" in str(error.value)


@pytest.mark.usefixtures("preserve_data_rng")
def test_atomic_energy_supplement(sparse_sources: tuple[str, str]) -> None:
    atomic = [
        DataRequirementItem("force", 3, atomic=True),
        DataRequirementItem("atom_ener", 1, atomic=True),
    ]
    with closing(_datasets(sparse_sources, atomic)) as group:
        for data in (*group.children, group):
            # Frame 3 also resolves the two atomic offsets independently.
            sampler = make_stat_sampler(data, 1, labels=atomic)
            bias, _ = compute_output_stats(sampler, 2, "energy")
            np.testing.assert_array_equal(bias["energy"][:, 0], [2.0, -2.0])


@pytest.mark.usefixtures("preserve_data_rng")
def test_supplement_skips_noncontributing_frames(tmp_path: Path) -> None:
    columns = {
        "coord": np.zeros((4, 3)),
        "box": np.tile(np.eye(3).ravel() * 20, (4, 1)),
        "energy": np.array([8.0, 9.0, 0.0, 7.0]),
        "real_atom_types": np.array([[0], [0], [1], [1]], dtype=np.int32),
    }
    write_system(tmp_path, np.zeros(1, dtype=int), [columns], type_map=["O", "H"])
    data = DeepmdDataSystem([str(tmp_path)], 1, type_map=["O", "H"])
    labels = [DataRequirementItem("energy", 1)]
    data.add_data_requirements(labels)
    sample = make_stat_sampler(data, 1, labels=labels)
    bias, _ = compute_output_stats(sample, 2, "energy", atom_exclude_types=[0])
    np.testing.assert_array_equal(bias["energy"], [[0.0], [0.0]])
    np.testing.assert_array_equal(sample()[0]["atype"], [[0]])


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("long_name", ["atom_energy", "atomic_energy"])
@pytest.mark.parametrize("explicit", [False, True])
def test_lmdb_supplemental_atomic_energy(
    tmp_path: Path, long_name: str, explicit: bool
) -> None:
    """A long-name reference accompanies total energy only during calibration."""
    path = _create_lmdb(str(tmp_path / "energy.lmdb"), nframes=3, natoms=2)
    with lmdb.open(path) as db, db.begin(write=True) as txn:
        for index in range(3):
            frame = water_frame(2)
            del frame["energies"]
            if index == 1:
                frame[long_name] = {
                    "type": "<f8",
                    "data": np.array([2.0, 3.0]).tobytes(),
                }
            if index == 2:
                frame["energies"] = {"type": "<f8", "data": np.array([9.0]).tobytes()}
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))
    labels = [DataRequirementItem("energy", 1)]
    if explicit:
        labels.append(DataRequirementItem("atom_ener", 1, atomic=True))
    with closing(LmdbDataSystem(path, ["O", "H"], 1, num_workers=0)) as data:
        data.add_data_requirements(labels)
        assert data.get_stat_nsystems() == 1
        sampler = make_stat_sampler(data, 1, labels=labels)
        bias, _ = compute_output_stats(sampler, 2, "energy", atom_exclude_types=[])
        expected = [4.5, 4.5] if explicit else [2.0, 3.0]
        np.testing.assert_allclose(bias["energy"].ravel(), expected)
        assert "atom_energy" not in data.get_batch()


def test_output_statistics_count_labeled_frames_across_sources() -> None:
    """An unlabeled source and padded slots do not change the fitted bias."""
    plain = {"natoms": np.array([[1, 1, 1]])}
    labeled = {"energy": np.array([[1.0]]), "find_energy": True}
    padded = {
        "natoms": np.tile([2, 2, 2], (2, 1)),
        "real_natoms_vec": np.tile([2, 2, 1], (2, 1)),
        "energy": np.array([[5.0], [9.0]]),
        "find_energy": True,
    }
    # Three frames with one physical atom each contribute equal weight.
    bias, std = compute_output_stats([plain, plain | labeled, padded], 1, "energy")
    np.testing.assert_allclose(bias["energy"], [[5.0]])
    np.testing.assert_allclose(std["energy"], [[np.std([1.0, 5.0, 9.0])]])
