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
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)

from ....cases.data.lmdb import (
    _array,
    _create_lmdb,
    _create_lmdb_with_extra_keys,
    _create_mixed_nloc_lmdb,
    water_frame,
)
from ...support.lmdb import (
    incomplete_atomic_labels,
    phantom_hessians,
)

pytestmark = pytest.mark.cpu_ci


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
        reader.add_data_requirements(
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
            frame = water_frame(seed=i)
            frame["find_energy"] = 0.0
            txn.put(format(i, "012d").encode(), msgpack.packb(frame, use_bin_type=True))

    _check_unavailable_energy(path, batch_size=1, filtered=False)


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


@pytest.mark.parametrize("batch_size", [1, 2])
def test_incomplete_atomic_bias_column(tmp_path: Path, batch_size: int) -> None:
    """A task fitting total energies ignores unrequested atomic observations."""
    path = incomplete_atomic_labels(tmp_path)
    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size=batch_size, num_workers=0)
    ) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1)])
        bias, _ = compute_output_stats(make_stat_input(data, 2), 2, "energy")
        np.testing.assert_allclose(bias["energy"].sum(), 3.0)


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


def test_lmdb_model_conditions(tmp_path: Path) -> None:
    """Training and statistics use the same task-specific projection."""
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
        stats = next(data.iter_stat_batches(0))
        train = data.get_batch()
        for batch in (train, stats):
            assert not {"aparam", "spin", "charge_spin"} & batch.keys()
            np.testing.assert_array_equal(batch["fparam"], raw["fparam"][batch["fid"]])
            for key in ("energy", "force"):
                assert key not in batch and f"find_{key}" not in batch


def test_task_ignores_unrelated_observations(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "properties"), nframes=1)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = water_frame()
        frame["score"] = 0.5
        frame["energies"] = _array(np.array([1.0, 2.0]))
        txn.put(b"000000000000", msgpack.packb(frame))
    with closing(LmdbDataSystem(path, None, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("score", 1)])
        (stats,) = make_stat_input(data, 1)
        for batch in (stats, data.get_batch(), data.data_systems[0].get_test()):
            assert batch["score"].item() == 0.5
            assert not {"force", "energy"} & batch.keys()
    with closing(LmdbDataReader(path, None)) as reader:
        with pytest.raises(ValueError, match=r"energy.*expects shape"):
            reader.decode_batch([0])


def test_optional_atom_columns_across_batches(tmp_path: Path) -> None:
    """A frame without forces cannot determine the layout of later forces."""
    path = _create_lmdb(str(tmp_path / "columns.lmdb"), nframes=3, natoms=5)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i, nloc in enumerate((5, 2, 3)):
            frame = water_frame(nloc, seed=i)
            if i == 0:
                del frame["forces"]
            else:
                frame["custom"] = frame["forces"]
                frame["atom_types"]["shape"] = (1, nloc)
            txn.put(format(i, "012d").encode(), msgpack.packb(frame, use_bin_type=True))

    types = ["O", "H"]
    with closing(LmdbDataReader(path, types)) as reader:
        assert "force" not in reader.decode_batch([0])
        raw = {
            i: np.frombuffer(
                water_frame(nloc, i)["forces"]["data"], dtype=np.float64
            ).reshape(nloc, 3)
            for i, nloc in ((1, 2), (2, 3))
        }
        forces = {
            i: values.astype(GLOBAL_NP_FLOAT_PRECISION) for i, values in raw.items()
        }
        padded = reader.decode_batch([2, 1])
        np.testing.assert_array_equal(padded["force"][0], forces[2], strict=True)
        np.testing.assert_array_equal(padded["force"][1, :2], forces[1])
        np.testing.assert_array_equal(padded["force"][1, 2], 0)
        np.testing.assert_array_equal(padded["custom"][0], raw[2], strict=True)
        np.testing.assert_array_equal(padded["custom"][1, :2], raw[1], strict=True)
        np.testing.assert_array_equal(padded["custom"][1, 2], 0)
    with closing(LmdbDataReader(path, types)) as reader:
        visits = []

        def observe(frame: dict, index: int) -> dict:
            visits.append(index)
            return frame

        reader.set_frame_transform(observe)
        first = reader.decode_batch([2, 1], ragged=True)
        assert visits == [2, 1]
        np.testing.assert_array_equal(
            first["custom"], np.concatenate([raw[2], raw[1]]), strict=True
        )

    for workers in (0, 2):
        with closing(
            LmdbDataSystem(path, types, batch_size="mix:5", seed=1, num_workers=workers)
        ) as data:
            data.add_data_requirements(
                [
                    DataRequirementItem("energy", 1),
                    DataRequirementItem("force", 3, atomic=True),
                ]
            )
            data.use_ragged_batches(True)
            assert not next(data.iter_stat_batches(2))["find_force"]
            batches = [data.get_batch() for _ in range(data.nbatches[0])]
            pair = next(batch for batch in batches if len(batch["fid"]) == 2)
            np.testing.assert_array_equal(
                pair["force"], np.concatenate([forces[i] for i in pair["fid"]])
            )


def test_ragged_batches_statistics_and_chunked_validation(tmp_path: Path) -> None:
    """Training, statistics and validation retain every frame of mixed sizes."""
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size="mix:30", seed=1, num_workers=0)
    ) as data:
        data.add_data_requirements(
            [
                DataRequirementItem("energy", 1, high_prec=True),
                DataRequirementItem("force", 3, atomic=True, must=False),
            ]
        )
        data.use_ragged_batches(True)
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

        expected = {
            size: [
                np.frombuffer(water_frame(size, i)["energies"]["data"])[0] for i in rows
            ]
            for size, rows in ((6, range(4)), (9, range(4, 8)), (12, range(8, 10)))
        }
        sampled = make_stat_input(data, 100)
        assert {
            sample["atype"].shape[1]: sample["energy"].ravel().tolist()
            for sample in sampled
        } == expected
        observed = {}
        for view in data.data_systems:
            for chunk in view.iter_test(chunk_atoms=24):
                assert chunk["type"].ndim == 2
                observed.setdefault(chunk["type"].shape[1], []).extend(
                    chunk["energy"].ravel()
                )
        assert observed == expected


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


def test_hessians_with_inactive_slots(tmp_path: Path) -> None:
    path = phantom_hessians(tmp_path)
    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size="mix:120", num_workers=0)
    ) as ordinary:
        ordinary.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        ordinary.use_ragged_batches(True)
        batch = ordinary.get_batch()
        assert (batch["atype"] >= 0).all() and "hessian" not in batch
        assert "atom_energy" not in next(ordinary.iter_stat_batches(0))

    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size="mix:120", num_workers=2)
    ) as data:
        data.add_data_requirements(
            [DataRequirementItem("hessian", 1, must=True, special_shape="hessian")]
        )
        batch = data.get_batch()
        width = 3 * batch["atype"].shape[1]
        for types, flat in zip(batch["atype"], batch["hessian"], strict=True):
            keep = np.repeat(types >= 0, 3)
            d = int(keep.sum())
            expected = np.zeros((width, width))
            expected[np.ix_(keep, keep)] = np.arange(d * d).reshape(d, d)
            np.testing.assert_array_equal(flat.reshape(width, width), expected)
