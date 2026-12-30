# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check statistical samples against stored labels and per-frame type counts."""

from contextlib import (
    closing,
)
from pathlib import (
    Path,
)

import h5py
import lmdb
import msgpack
import numpy as np

from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.group import (
    GroupedDataSystem,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.progress import (
    collect_training_data_progress,
)
from deepmd.data.samples import (
    make_stat_input,
    make_stat_sampler,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.utils.path import (
    DPPath,
)

from ...cases.data_files import (
    WATER_DATA,
    WATER_TRAIN,
)
from ...cases.lmdb import (
    _create_lmdb,
    _make_frame,
)
from ...cases.paths import (
    CASES,
    EXAMPLES,
)

DATA = CASES / "data"


def _samples(
    paths: list[Path],
    type_map: list[str],
    *extra: DataRequirementItem,
    one_pass: bool = False,
) -> list[dict]:
    systems = [str(path) for path in paths]
    requirements = [
        DataRequirementItem("energy", 1, high_prec=True),
        DataRequirementItem("force", 3, atomic=True),
        *extra,
    ]
    data = DeepmdDataSystem(systems, batch_size=1, test_size=1, type_map=type_map)
    data.add_data_requirements(requirements)
    samples = make_stat_input(data, 2, one_pass=one_pass)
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


def test_water_parameters() -> None:
    """Only the first ordinary water system supplies frame and atom parameters."""
    samples = _samples(
        [Path(WATER_DATA), Path(WATER_TRAIN)],
        ["O", "H"],
        DataRequirementItem("fparam", 2),
        DataRequirementItem("aparam", 1, atomic=True),
    )
    for index, row in enumerate(samples):
        assert row["atype"].shape == (2, 192)
        assert row["find_fparam"] == row["find_aparam"] == (index == 0)
    np.testing.assert_array_equal(samples[1]["fparam"], np.zeros((2, 2)))


def test_mixed_type_counts() -> None:
    (sample,) = _samples([DATA / "data_mixed_type"], ["O", "H"])
    counts = sample["real_natoms_vec"]
    assert counts.shape == (2, 4)
    np.testing.assert_array_equal(
        counts[:, 2:], (sample["atype"][..., None] == [0, 1]).sum(axis=1)
    )


def test_spin() -> None:
    """One pass limits the sampler to the available frames in a short system."""
    single = DATA / "NiO" / "single"
    samples = _samples(
        [EXAMPLES / "datasets" / "nio" / "train" / "0", single],
        ["Ni", "O"],
        DataRequirementItem("spin", 3, atomic=True, must=True),
        one_pass=True,
    )
    assert [row["spin"].shape[0] for row in samples] == [2, 1]
    types = np.loadtxt(single / "type.raw", dtype=int).reshape(1, -1)
    np.testing.assert_array_equal(samples[1]["atype"], types)
    for key in ("box", "coord", "energy", "force", "spin"):
        expected = np.load(single / "set.000" / f"{key}.npy").reshape(1, -1)
        np.testing.assert_array_equal(samples[1][key], expected)


def test_sparse_sample_weights_and_training_progress(tmp_path: Path) -> None:
    """A set boundary, a label index and a second source cannot change a fit."""
    directory = tmp_path / "data"
    directory.mkdir()
    (directory / "type.raw").write_text("0 1")
    archive = tmp_path / "data.h5"
    lmdb_path = _create_lmdb(str(tmp_path / "frames.lmdb"), nframes=5, natoms=2)
    with (
        h5py.File(archive, "w") as h5,
        lmdb.open(lmdb_path) as db,
        db.begin(write=True) as txn,
    ):
        h5["type.raw"] = [0, 1]
        metadata = msgpack.unpackb(txn.get(b"__metadata__"))
        metadata["label_availability"] = {
            "version": 1,
            "signatures": [["force"], ["atom_ener", "energy", "force"]],
            "frame_ids": bytes([0, 0, 0, 1, 1]),
        }
        txn.put(b"__metadata__", msgpack.packb(metadata))
        for index, ids in enumerate((np.arange(3), np.arange(3, 5))):
            folder = directory / f"set.{index:03d}"
            folder.mkdir()
            coord = np.arange(6.0) + ids[:, None]
            values = {
                "coord": coord,
                "box": np.tile(np.eye(3).ravel() * 10, (len(ids), 1)),
                "force": coord * 2,
            }
            if index:
                values["energy"] = np.array([0.0, 8.0])
                values["atom_ener"] = np.array([[2.0, -2.0], [6.0, 2.0]])
            for key, column in values.items():
                np.save(folder / key, column)
                h5[f"{folder.name}/{key}.npy"] = column
            for i, frame_id in enumerate(ids):
                frame = _make_frame(2)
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

    def datasets(labels: list[DataRequirementItem]) -> GroupedDataSystem:
        types = ["O", "H"]
        sources = [
            DeepmdDataSystem([str(path)], 2, 1, type_map=types)
            for path in (directory, archive)
        ]
        sources.append(LmdbDataSystem(lmdb_path, types, 2, num_workers=0, seed=4))
        group = GroupedDataSystem(sources, [0.1, 0.6, 0.3], seed=8)
        group.add_data_requirements(labels)
        return group

    force = DataRequirementItem("force", 3, atomic=True)
    cache = DPPath(str(tmp_path), "r")
    with closing(datasets([force])) as group:
        for data in (*group.children, group):
            # A force-only task uses neither stored energies nor a cached shift.
            sampler = make_stat_sampler(data, 10, labels=[force])
            assert all("energy" not in row for row in sampler())
            assert compute_output_stats(sampler, 2, "energy", cache) == ({}, {})

    with closing(datasets([force, DataRequirementItem("energy", 1)])) as group:
        for source in group.children:
            source.get_batch()
        before = collect_training_data_progress({"training": group})
        for data in (*group.children, group):
            systems = 3 if data is group else 1
            sample = make_stat_input(data, 1)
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

    atomic = [force, DataRequirementItem("atom_ener", 1, atomic=True)]
    with closing(datasets(atomic)) as group:
        for data in (*group.children, group):
            # Frame 3 also resolves the two atomic offsets independently.
            sampler = make_stat_sampler(data, 1, labels=atomic)
            bias, _ = compute_output_stats(sampler, 2, "energy")
            np.testing.assert_array_equal(bias["energy"][:, 0], [2.0, -2.0])
