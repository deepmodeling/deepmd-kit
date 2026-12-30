# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared LMDB data-system statistics and bounded validation views."""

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

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb.batch import (
    _merge_lmdb_chunks,
    collate_lmdb_frames,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.samples import (
    make_stat_input,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _create_lmdb_with_extra_keys,
    _create_mixed_nloc_lmdb,
    _make_frame,
)


def test_lmdb_batch_cells(tmp_path: Path) -> None:
    """Raw geometry is frame-local while model inputs need a uniform boundary."""
    path = _create_lmdb(str(tmp_path / "cells.lmdb"), nframes=2, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in (0, 1):
            key = format(index, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            frame["coords"]["data"] = np.array([[0, 0, 0], [9.9, 0, 0]]).tobytes()
            if index == 1:
                del frame["cells"], frame["forces"]
            txn.put(key, msgpack.packb(frame, use_bin_type=True))

    types = ["O", "H"]
    with closing(LmdbDataReader(path, types, batch_size=2)) as reader:
        reader.add_data_requirement(
            [
                DataRequirementItem("force", 3, atomic=True),
                DataRequirementItem(
                    "pair_margin", 1, default=1.0, source_policy="derived"
                ),
            ]
        )
        order = [1, 0, 0]
        for batch in (
            reader.decode_batch(order),
            _merge_lmdb_chunks([reader.decode_batch([1]), reader.decode_batch([0, 0])]),
        ):
            np.testing.assert_array_equal(batch["box"][0], 0)
            np.testing.assert_array_equal(batch["box"][1], reader[0]["box"])
            np.testing.assert_allclose(
                batch["pair_margin"][:, 0], [9.9, 0.1, 0.1], atol=1e-6
            )
            np.testing.assert_array_equal(batch["find_force"], [0, 1, 1])
        with pytest.raises(ValueError, match="periodic and nonperiodic"):
            collate_lmdb_frames([reader[0], reader[1]])

    with closing(LmdbDataSystem(path, types, batch_size=2, num_workers=0)) as data:
        with pytest.raises(ValueError, match="periodic and nonperiodic"):
            data.get_batch()
        with pytest.raises(ValueError, match="periodic and nonperiodic"):
            next(data.iter_stat_batches(0))

    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = msgpack.unpackb(txn.get(b"000000000000"), raw=False)
        frame["cells"]["data"] = np.zeros((3, 3)).tobytes()
        txn.put(b"000000000000", msgpack.packb(frame, use_bin_type=True))
    with closing(LmdbDataSystem(path, types, batch_size=2, num_workers=0)) as data:
        assert data.get_batch().get("box") is None
        assert next(data.iter_stat_batches(0)).get("box") is None

        def predict(
            coord: np.ndarray,
            atype: np.ndarray,
            box: np.ndarray | None,
            **kwargs: object,
        ) -> dict[str, np.ndarray]:
            assert box is None
            return {"energy": np.ones((*atype.shape, 1))}

        samples = make_stat_input(data, 1)
        bias, _ = compute_output_stats(samples, 2, "energy", model_forward=predict)
        np.testing.assert_allclose(
            bias["energy"].sum(), samples[0]["energy"].mean() - 2
        )


def test_unavailable_bias_labels(tmp_path: Path) -> None:
    """Only a declared output requires a search for missing labels."""
    path = _create_lmdb(str(tmp_path / "labels.lmdb"), nframes=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i in range(2):
            frame = _make_frame(seed=i)
            frame["find_energy"] = 0.0
            txn.put(format(i, "012d").encode(), msgpack.packb(frame, use_bin_type=True))

    with closing(LmdbDataSystem(path, ["O", "H"], batch_size=1, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        assert compute_output_stats(make_stat_input(data, 1), 2, "energy") == ({}, {})
    with closing(LmdbDataSystem(path, ["O", "H"], batch_size=1, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1)])
        with pytest.raises(
            RuntimeError, match="No available labels for output 'energy'"
        ):
            compute_output_stats(make_stat_input(data, 1), 2, "energy")


def test_incomplete_atomic_bias_column(tmp_path: Path) -> None:
    """A flag without data cannot override a complete global energy column."""
    path = _create_lmdb(str(tmp_path / "atomic.lmdb"), nframes=2, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in range(2):
            frame = _make_frame(2, seed=index)
            frame["energies"]["data"] = np.array([2.0 + 2 * index]).tobytes()
            if index == 0:
                frame["atomic_energy"] = {
                    "type": "<f8",
                    "data": np.array([10.0, 20.0]).tobytes(),
                }
            else:
                frame["find_atomic_energy"] = 0.0
            txn.put(format(index, "012d").encode(), msgpack.packb(frame))

    with closing(LmdbDataSystem(path, ["O", "H"], batch_size=2, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1)])
        reader = data._reader
        for order in ([0, 1], [1, 0]):
            for batch in (
                reader.decode_batch(order),
                collate_lmdb_frames([reader[i] for i in order]),
                _merge_lmdb_chunks([reader.decode_batch([i]) for i in order]),
            ):
                assert "atom_energy" not in batch
                assert batch["find_atom_energy"] == 0.0
        bias, _ = compute_output_stats(make_stat_input(data, 1), 2, "energy")
        np.testing.assert_allclose(bias["energy"].sum(), 3.0)


def test_optional_energy_across_stat_batches(tmp_path: Path) -> None:
    """Only batches with a complete optional column contribute to the fit."""
    path = _create_lmdb(str(tmp_path / "global.lmdb"), nframes=3, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = _make_frame(2, seed=1)
        del frame["energies"]
        frame["find_energy"] = 0.0
        txn.put(b"000000000001", msgpack.packb(frame))

    with closing(LmdbDataSystem(path, ["O", "H"], batch_size=2, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        bias, _ = compute_output_stats(make_stat_input(data, 2), 2, "energy")
        np.testing.assert_allclose(bias["energy"].sum(), data._reader[2]["energy"])


def test_filtered_bias_labels(tmp_path: Path) -> None:
    """The retained rows determine whether an optional energy is observed."""
    path = _create_lmdb(str(tmp_path / "filtered.lmdb"), nframes=2, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, distance in enumerate((0.5, 2.0)):
            frame = _make_frame(2, seed=index)
            frame["coords"]["data"] = np.array([[0, 0, 0], [distance, 0, 0]]).tobytes()
            frame["find_energy"] = float(index == 0)
            txn.put(format(index, "012d").encode(), msgpack.packb(frame))

    margin = DataRequirementItem("pair_margin", 1, default=1.0, source_policy="derived")
    with closing(LmdbDataSystem(path, ["O", "H"], batch_size=2, num_workers=0)) as data:
        data.add_data_requirements(
            [DataRequirementItem("force", 3, atomic=True), margin]
        )
        samples = make_stat_input(data, 1, min_pair_dist=1.0)
        assert "energy" not in samples[0] and "find_energy" not in samples[0]
        assert compute_output_stats(samples, 2, "energy") == ({}, {})
    with closing(LmdbDataSystem(path, ["O", "H"], batch_size=2, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1), margin])
        samples = make_stat_input(data, 1, min_pair_dist=1.0)
        with pytest.raises(
            RuntimeError, match="No available labels for output 'energy'"
        ):
            compute_output_stats(samples, 2, "energy")


def test_lmdb_model_conditions(tmp_path: Path) -> None:
    """Task projection retains only declared conditions and keeps bias labels."""
    path = _create_lmdb_with_extra_keys(
        str(tmp_path / "conditions.lmdb"),
        nframes=2,
        extra_keys={
            "fparam": (lambda n: (2,), np.float64),
            "aparam": (lambda n: (n, 1), np.float64),
            "spin": (lambda n: (n, 3), np.float64),
            "charge_spin": (lambda n: (2,), np.float64),
        },
    )
    types = ["O", "H"]
    with closing(LmdbDataReader(path, types)) as reader:
        raw = reader.decode_batch([0, 1])
        assert {"fparam", "aparam", "spin", "charge_spin"} <= raw.keys()
    with closing(LmdbDataSystem(path, types, batch_size=2, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("fparam", 2)])
        for batch in (data.get_batch(), next(data.iter_stat_batches(0))):
            assert not {"aparam", "spin", "charge_spin"} & batch.keys()
            for key in ("energy", "force", "fparam"):
                np.testing.assert_array_equal(batch[key], raw[key][batch["fid"]])


def test_optional_atom_columns_across_batches(tmp_path: Path) -> None:
    """A frame without forces cannot determine the layout of later forces."""
    path = _create_lmdb(str(tmp_path / "columns.lmdb"), nframes=3, natoms=5)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i, nloc in enumerate((5, 2, 3)):
            frame = _make_frame(nloc, seed=i)
            if i == 0:
                del frame["forces"]
            txn.put(format(i, "012d").encode(), msgpack.packb(frame, use_bin_type=True))

    types = ["O", "H"]
    with closing(LmdbDataReader(path, types)) as reader:
        assert "force" not in reader.decode_batch([0])
        forces = {i: reader[i]["force"] for i in (1, 2)}
        padded = reader.decode_batch([2, 1])
        np.testing.assert_array_equal(padded["force"][0], forces[2])
        np.testing.assert_array_equal(padded["force"][1, :2], forces[1])
        np.testing.assert_array_equal(padded["force"][1, 2], 0)

    for workers in (0, 2):
        with closing(
            LmdbDataSystem(path, types, batch_size="mix:5", seed=1, num_workers=workers)
        ) as data:
            data.add_data_requirements([DataRequirementItem("energy", 1)])
            data.use_ragged_batches(True)
            assert "force" not in next(data.iter_stat_batches(2))
            batches = [data.get_batch() for _ in range(data.nbatches[0])]
            pair = next(batch for batch in batches if len(batch["fid"]) == 2)
            np.testing.assert_array_equal(
                pair["force"], np.concatenate([forces[i] for i in pair["fid"]])
            )


def test_ragged_batches_statistics_and_chunked_validation(tmp_path: Path) -> None:
    """Training, statistics and validation retain every frame of mixed sizes."""
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    data = LmdbDataSystem(path, ["O", "H"], batch_size="mix:30", seed=1, num_workers=0)
    data.add_data_requirements(
        [
            DataRequirementItem("energy", 1, atomic=False, must=False, high_prec=True),
            DataRequirementItem("force", 3, atomic=True, must=False),
        ]
    )
    data.use_ragged_batches(True)
    try:
        batch = data.get_batch()
        assert batch["atype"].ndim == 1
        assert batch["coord"].shape[0] == int(batch["n_node"].sum())
        assert (batch["atype"] >= 0).all()
        pass_length = data.get_batch_pass_length()
        assert pass_length == data.nbatches[0]
        frame_ids = list(batch["fid"])
        for _ in range(pass_length - 1):
            frame_ids.extend(data.get_batch()["fid"])
        np.testing.assert_array_equal(np.sort(frame_ids), np.arange(10))

        sampled = make_stat_input(data, 100)
        assert {sample["atype"].shape[1] for sample in sampled} == {6, 9, 12}
        assert sum(sample["coord"].shape[0] for sample in sampled) == 10

        frame_count = 0
        for view in data.data_systems:
            for chunk in view.iter_test(chunk_atoms=24):
                assert chunk["type"].ndim == 2
                frame_count += chunk["type"].shape[0]
        assert frame_count == 10
    finally:
        data.close()


def test_distributed_padding_repeats_the_first_batch_of_each_epoch(
    tmp_path: Path,
) -> None:
    """Interleaving both ranks recovers the serial epoch and its first batch."""
    path = _create_lmdb(str(tmp_path / "grouped.lmdb"), nframes=10, natoms=6)
    options = {"batch_size": 2, "seed": 17, "num_workers": 0}
    distributed = {**options, "world_size": 2}
    with (
        closing(LmdbDataSystem(path, type_map=None, **options)) as serial,
        closing(LmdbDataSystem(path, ["O", "H"], rank=0, **distributed)) as first,
        closing(LmdbDataSystem(path, ["O", "H"], rank=1, **distributed)) as second,
    ):
        assert serial.get_ntypes() == 2
        assert serial.get_batch_pass_length() == 5
        epochs = [[serial.get_batch()["fid"] for _ in range(5)] for _ in range(2)]
        assert epochs[0][0] != epochs[1][0]
        assert first.nbatches == second.nbatches == [5]
        for expected in epochs:
            assert sorted(frame for batch in expected for frame in batch) == list(
                range(10)
            )
            actual = [
                rank.get_batch()["fid"] for _ in range(3) for rank in (first, second)
            ]
            assert first.get_batch_pass_length() == second.get_batch_pass_length() == 3
            assert actual == [*expected, expected[0]]
