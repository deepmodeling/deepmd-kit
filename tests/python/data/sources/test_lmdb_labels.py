# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB field availability, default values and label signatures."""

import os
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb import (
    availability,
)
from deepmd.data.lmdb import legacy as scalar_plans
from deepmd.data.lmdb.batch import (
    _merge_lmdb_chunks,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.sampling import (
    LmdbBatchSampler,
    collect_lmdb_sampling_groups,
)
from deepmd.data.lmdb.validation import (
    LmdbTestData,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.data.lmdb import (
    _array,
    _create_lmdb,
    _create_lmdb_with_extra_keys,
    water_frame,
)
from ...support.lmdb import (
    incomplete_atomic_labels,
)


def test_incomplete_atomic_column_in_either_order(tmp_path: Path) -> None:
    path = incomplete_atomic_labels(tmp_path)
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        reader.add_data_requirements([DataRequirementItem("energy", 1)])
        for order in ([0, 1], [1, 0]):
            for batch in (
                reader.decode_batch(order),
                _merge_lmdb_chunks([reader.decode_batch([i]) for i in order]),
            ):
                assert "atom_energy" not in batch
                assert batch["find_atom_energy"] == 0.0
                np.testing.assert_array_equal(
                    batch["energy"].ravel(), 2.0 + 2 * np.array(order)
                )


def test_mandatory_fields_require_available_payloads(tmp_path: Path) -> None:
    """Mandatory inputs fail on decode even if an availability flag is set."""
    path = _create_lmdb(str(tmp_path / "mandatory_spin.lmdb"), nframes=3)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = water_frame(seed=1)
        frame["spin"] = frame["forces"]
        frame["find_spin"] = 0.0
        txn.put(b"000000000001", msgpack.packb(frame))
        frame = water_frame(seed=2)
        frame["find_spin"] = 1.0
        txn.put(b"000000000002", msgpack.packb(frame))

    requirement = [DataRequirementItem("spin", 3, atomic=True, must=True)]
    with closing(LmdbDataReader(path, ["O", "H"])) as reader:
        reader.add_data_requirements(requirement)
        reasons = ["field is absent", "find_spin=0", "despite find_spin=1"]
        for index, reason in enumerate(reasons):
            message = rf"spin.*frame {index}.*mandatory_spin\.lmdb.*{reason}"
            with pytest.raises(RuntimeError, match=message):
                reader[index]

    data = LmdbTestData(path, type_map=["O", "H"], shuffle_test=False)
    data.add_data_requirements(requirement)
    with pytest.raises(
        RuntimeError, match=r"spin.*frame 0.*mandatory_spin\.lmdb.*field is absent"
    ):
        data.get_test_by_indices([0])
    with pytest.raises(RuntimeError, match="spin"):
        data.get_test()


def test_sparse_labels_follow_frame_order_across_chunks(tmp_path: Path) -> None:
    """An unindexed pass can mix real zeros, missing payloads and masked labels."""
    path = _create_lmdb(str(tmp_path / "sparse.lmdb"), nframes=4)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in range(4):
            frame = water_frame(seed=index)
            if index == 0:
                frame["forces"]["data"] = np.zeros((6, 3)).tobytes()
            elif index == 1:
                del frame["forces"]
                frame["find_force"] = 1.0
            elif index == 2:
                frame["find_force"] = 0.0
            else:
                frame["frame_mask"] = _array(np.array([False]))
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=4)) as reader:
        reader.add_data_requirements(
            [DataRequirementItem("force", 3, atomic=True, default=7.0)]
        )
        with mock.patch.object(reader, "_transaction", side_effect=AssertionError):
            assert len(collect_lmdb_sampling_groups(reader)) == 1
            assert len(LmdbBatchSampler(reader)) == 1

        order = [1, 0, 2, 0, 3]
        raw = np.frombuffer(water_frame(seed=3)["forces"]["data"])
        expected = raw.reshape(6, 3).astype(GLOBAL_NP_FLOAT_PRECISION)
        for batch in (
            reader.decode_batch(order),
            _merge_lmdb_chunks(
                [reader.decode_batch(order[:3]), reader.decode_batch(order[3:])]
            ),
            reader.test_data().get_test_by_indices(order),
        ):
            np.testing.assert_array_equal(batch["find_force"], [0, 1, 0, 1, 1])
            np.testing.assert_array_equal(
                batch["frame_mask"], [True, True, True, True, False], strict=True
            )
            force = batch["force"].reshape(len(order), 6, 3)
            np.testing.assert_array_equal(force[[0, 2]], 7.0)
            np.testing.assert_array_equal(force[[1, 3]], 0.0)
            assert force.dtype == GLOBAL_NP_FLOAT_PRECISION
            np.testing.assert_array_equal(force[4], expected)
        assert reader.decode_batch([1, 2])["find_force"] == 0.0
        assert reader.decode_batch([0, 3])["find_force"] == 1.0


def test_valid_default_does_not_trigger_exact_partition(tmp_path: Path) -> None:
    """Present, absent and masked sources share a batch when defaults are valid."""
    path = _create_lmdb(str(tmp_path / "defaults"), nframes=3)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in (0, 2):
            frame = water_frame(seed=index)
            frame["atom_pref"] = {
                "type": "<f8",
                "shape": (6,),
                "data": np.full(6, 2.0).tobytes(),
            }
            for key, row, values in (
                ("fparam", 0, [2.0, 3.0]),
                ("charge_spin", 2, [4.0, 5.0]),
            ):
                frame[key] = {
                    "type": "<f8",
                    "shape": (1, 2) if index == row else (2,),
                    "data": np.array(values).tobytes(),
                }
            if index == 2:
                frame["find_atom_pref"] = 0.0
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))
    requirements = [
        DataRequirementItem("energy", 1),
        DataRequirementItem("force", 3, atomic=True),
        DataRequirementItem(
            "atom_pref", 1, atomic=True, repeat=3, default=1.0, source_policy="default"
        ),
        *(
            DataRequirementItem(
                key, 2, default=np.array([0.0, 1.0]), source_policy="default"
            )
            for key in ("fparam", "charge_spin")
        ),
    ]
    order = [0, 1, 2]
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=3)) as reader:
        reader.add_data_requirements(requirements)
        ((_, indices),) = collect_lmdb_sampling_groups(reader)
        np.testing.assert_array_equal(indices, order)
        data = LmdbTestData(path, type_map=["O", "H"], shuffle_test=False)
        data.add_data_requirements(requirements)
        assert len(list(data.iter_test(chunk_atoms=18))) == 1
        for batch in (reader.decode_batch(order), data.get_test_by_indices(order)):
            np.testing.assert_array_equal(batch["atom_pref"][0], np.full(18, 2.0))
            np.testing.assert_array_equal(batch["atom_pref"][1:], np.ones((2, 18)))
            np.testing.assert_array_equal(
                batch["fparam"], [[2.0, 3.0], [0.0, 1.0], [2.0, 3.0]]
            )
            np.testing.assert_array_equal(
                batch["charge_spin"], [[4.0, 5.0], [0.0, 1.0], [4.0, 5.0]]
            )
            assert batch["find_fparam"] == batch["find_charge_spin"] == 1.0


def test_dynamic_keys_and_repeat(tmp_path: Path) -> None:
    """Both reader families expand present and default values along the same axes."""
    path = _create_lmdb_with_extra_keys(
        str(tmp_path / "extra"),
        nframes=2,
        extra_keys={
            "atom_pref": (lambda n: (n,), np.float64),
            "fparam": (lambda n: (3,), np.float64),
        },
    )
    with lmdb.open(path, readonly=True) as env, env.begin() as txn:
        rows = []
        for i in range(2):
            payload = msgpack.unpackb(txn.get(f"{i:012d}".encode()))
            rows.append(np.frombuffer(payload["atom_pref"]["data"]))
        values = np.stack(rows)
    names = ["O", "H"]
    data = LmdbTestData(path, names, shuffle_test=False)
    raw = data.get_test()
    with closing(LmdbDataReader(path, names)) as reader:
        frame = reader[0]
        for fields in (raw, frame):
            for key in ("atom_pref", "fparam", "energy"):
                assert key in fields
                assert fields[f"find_{key}"] == 1.0
        assert frame["find_aparam"] == frame["find_spin"] == 0.0
        np.testing.assert_array_equal(frame["atom_pref"], values[0])
        rounded = values.astype(GLOBAL_NP_FLOAT_PRECISION)
        np.testing.assert_array_equal(raw["atom_pref"], rounded)
        expected = np.repeat(rounded, 3, axis=1)
        assert expected.shape == (2, 18)

    requirements = [
        DataRequirementItem("atom_pref", 1, atomic=True, repeat=3),
        DataRequirementItem(
            "drdq", 6, atomic=True, repeat=2, default=1.25, dtype=np.float64
        ),
        DataRequirementItem("aux", 2, repeat=3, default=-2.0, dtype=np.float32),
    ]
    with closing(LmdbDataReader(path, names)) as reader:
        reader.add_data_requirements(requirements)
        data.add_data_requirements(requirements)
        frame = reader[0]
        batch = data.get_test()
        assert frame["atom_pref"].dtype == GLOBAL_NP_FLOAT_PRECISION
        assert batch["atom_pref"].dtype == GLOBAL_NP_FLOAT_PRECISION
        np.testing.assert_array_equal(frame["atom_pref"], expected[0])
        np.testing.assert_array_equal(batch["atom_pref"], expected)
        for key, width, dtype, fill in (
            ("drdq", 72, np.float64, 1.25),
            ("aux", 6, np.float32, -2.0),
        ):
            assert frame[key].shape == (width,)
            assert batch[key].shape == (2, width)
            for result in (frame, batch):
                assert result[f"find_{key}"] == 0.0
                assert result[key].dtype == dtype
                np.testing.assert_array_equal(result[key], fill)


def test_default_labels_follow_the_grid_and_hessian_extents(tmp_path: Path) -> None:
    """Infer default widths from grid points and Cartesian degrees of freedom."""
    path = _create_lmdb(str(tmp_path / "defaults"), nframes=2, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in range(2):
            frame = water_frame(2, seed=index)
            frame["grid"] = {
                "type": "<f8",
                "shape": (4, 3),
                "data": np.arange(12.0).tobytes(),
            }
            if index:
                frame["curvature"] = {
                    "type": "<f8",
                    "shape": (6, 6),
                    "data": np.eye(6).tobytes(),
                }
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        reader.add_data_requirements(
            [
                DataRequirementItem("grid", 3, special_shape="frame_major"),
                DataRequirementItem(
                    "density",
                    1,
                    special_shape="frame_major",
                    default=7.0,
                    source_policy="default",
                ),
                DataRequirementItem(
                    "curvature",
                    1,
                    special_shape="hessian",
                    default=3.0,
                    source_policy="default",
                ),
            ],
            select_fields=True,
        )
        for batch in (reader.decode_batch([0, 1]), reader.test_data().get_test()):
            np.testing.assert_array_equal(batch["curvature"][0], np.full(36, 3.0))
            np.testing.assert_array_equal(batch["curvature"][1], np.eye(6).ravel())
            np.testing.assert_array_equal(batch["density"].ravel(), np.full(8, 7.0))


def test_unregistered_force_keeps_mask_and_atom_axes(tmp_path: Path) -> None:
    """Masked force payloads cannot supply values or axes to statistics."""
    path = _create_lmdb(str(tmp_path / "masked.lmdb"), nframes=3, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, shape in enumerate(((1, 2, 3), (6,)), start=1):
            frame = water_frame(natoms=2, seed=index)
            frame["forces"]["shape"] = shape
            frame["forces"]["data"] = np.full(shape, np.nan).tobytes()
            frame["find_force"] = 0.0
            txn.put(format(index, "012d").encode(), msgpack.packb(frame))

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=3)) as reader:
        reader.add_data_requirements(
            [DataRequirementItem("energy", 1)], select_fields=True
        )
        for order in ([0, 1, 2], [2, 1, 0]):
            batch = reader.decode_batch(order)
            labeled = np.asarray(order) == 0
            np.testing.assert_array_equal(batch["find_force"], labeled)
            np.testing.assert_array_equal(
                batch["force"][labeled], reader[0]["force"][None]
            )
            np.testing.assert_array_equal(batch["force"][~labeled], 0.0)


def test_atomic_labels_share_field_names_and_axes(tmp_path: Path) -> None:
    """Atomic fields, defaults and flags share the same name in both readers."""
    path = _create_lmdb_with_extra_keys(
        str(tmp_path / "atomic-label.lmdb"),
        nframes=2,
        natoms=6,
        extra_keys={
            "atomic_dipole": (lambda n: (n, 3), np.float64),
            "atomic_volume": (lambda n: (1,), np.float64),
            "atom_ener": (lambda n: (n,), np.float64),
        },
    )
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        key = b"000000000001"
        frame = msgpack.unpackb(txn.get(key), raw=False)
        frame["find_atomic_dipole"] = 0.0
        frame["find_atomic_volume"] = 0.0
        frame["atom_ener"]["shape"] = (6, 1)
        txn.put(key, msgpack.packb(frame, use_bin_type=True))
    td = LmdbTestData(path, type_map=["O", "H"], shuffle_test=False)
    td.add_data_requirements(
        [
            DataRequirementItem("atom_dipole", 3, atomic=True, must=True),
            DataRequirementItem("atomic_volume", 1, must=True),
        ]
    )
    result = td.get_test_by_indices([0, 0])
    assert result["find_atom_dipole"] == 1.0
    assert result["atom_dipole"].shape == (2, 18)
    with closing(LmdbDataReader(path, ["O", "H"])) as reader:
        reader.add_data_requirements(
            [
                DataRequirementItem("atomic_dipole", 3, atomic=True),
                DataRequirementItem("atomic_volume", 1),
                DataRequirementItem(
                    "atomic_weight",
                    1,
                    atomic=True,
                    default=1.0,
                    source_policy="default",
                ),
                DataRequirementItem("atom_ener", 1, atomic=True),
            ],
            select_fields=True,
        )
        order = [1, 0, 1]
        for batch in (
            reader.decode_batch(order),
            reader.test_data().get_test_by_indices(order),
        ):
            np.testing.assert_array_equal(batch["find_atomic_volume"], [0, 1, 0])
            np.testing.assert_array_equal(
                batch["atomic_volume"][1], result["atomic_volume"][0]
            )
            np.testing.assert_array_equal(batch["find_atom_dipole"], [0, 1, 0])
            np.testing.assert_array_equal(batch["atom_dipole"][0], 0.0)
            np.testing.assert_array_equal(
                batch["atom_dipole"][1].ravel(), result["atom_dipole"][0]
            )
            np.testing.assert_array_equal(batch["atom_weight"], 1.0)
            assert batch["find_atom_weight"] == 1.0
            stored = np.frombuffer(frame["atom_ener"]["data"])
            assert batch["atom_ener"].dtype == GLOBAL_NP_FLOAT_PRECISION
            np.testing.assert_array_equal(
                batch["atom_ener"][0].ravel(), stored.astype(GLOBAL_NP_FLOAT_PRECISION)
            )


def test_stored_availability_projects_active_labels_without_probing(
    tmp_path: Path,
) -> None:
    path = _create_lmdb(str(tmp_path / "indexed.lmdb"), nframes=4, natoms=6)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
        meta["label_availability"] = {
            "version": 1,
            "signatures": [["energy", "force"], ["energy"], ["force"]],
            "frame_ids": bytes([0, 1, 2, 0]),
        }
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
        for index, field in [(1, "forces"), (2, "energies")]:
            key = format(index, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            frame.pop(field, None)
            txn.put(key, msgpack.packb(frame, use_bin_type=True))
    with closing(LmdbDataReader(path, ["O", "H"])) as reader:
        reader.add_data_requirements(
            [DataRequirementItem("force", 3, atomic=True, must=False)]
        )
        with mock.patch.object(reader, "_transaction", side_effect=AssertionError):
            groups = reader.availability_groups(np.arange(4))
        assert [group.tolist() for group in groups] == [[0, 2, 3], [1]]
        reader.add_data_requirements([DataRequirementItem("energy", 1)])
        groups = reader.availability_groups(np.arange(4))
        assert [group.tolist() for group in groups] == [[0, 3], [1], [2]]
        # Training groups like labels. Validation caps the original frame
        # order once per atom count, then splits runs by label availability.
        (view,) = reader.data_systems
        chunks = list(view.iter_test(chunk_atoms=24, numb_test=2))
        assert [len(chunk["coord"]) for chunk in chunks] == [1, 1]
        assert [chunk["find_force"] for chunk in chunks] == [1, 0]


def test_stored_signature_encoding() -> None:
    parse = availability._StoredAvailability.from_metadata
    base = {
        "version": 1,
        "signatures": [["energy"], ["force"]],
        "frame_ids": bytes([0, 1]),
    }
    for patch in (
        {"version": True},
        {"version": 1.0},
        {"version": 2},
        {"frame_ids": [0, 1]},
        {"frame_ids": b""},
        {"frame_ids": b"abc"},
        {"frame_ids": bytes([0, 2])},
        *(
            {"signatures": rows}
            for rows in (
                [["forces"]],
                [[""]],
                [["find_force"]],
                [["force", "force"]],
                [["force", "energy"], ["energy", "force"]],
            )
        ),
    ):
        reason = "frame_ids" if "frame_ids" in patch else "label_availability"
        with pytest.raises(ValueError, match=reason):
            parse({"label_availability": {**base, **patch}}, 2)
    for rows, raw in [([], b""), ([[], ["energy"]], b"")]:
        empty = parse(
            {"label_availability": {**base, "signatures": rows, "frame_ids": raw}},
            0,
        )
        assert empty.project([]) is None
    for index in ({"version": 1, "signatures": [["energy"]]}, base):
        stored = parse({"label_availability": index}, 2)
        assert stored.project(["missing"]) is None


def test_failed_exact_scan_restores_random_read_environment(tmp_path: Path) -> None:
    """A failed sequential scan leaves the reader usable for training I/O."""
    path = _create_lmdb(
        str(tmp_path / "failed_exact_scan.lmdb"),
        nframes=2,
        natoms=6,
    )
    with lmdb.open(path) as env, env.begin(write=True) as transaction:
        key = format(1, "012d").encode()
        frame = msgpack.unpackb(transaction.get(key), raw=False)
        frame.pop("forces")
        transaction.put(key, msgpack.packb(frame, use_bin_type=True))

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=1)) as reader:
        reader.add_data_requirements(
            [DataRequirementItem("force", 3, atomic=True, must=False)]
        )
        reader.use_scalar_groups(True)
        with mock.patch.object(
            scalar_plans,
            "_scan_availability_index",
            side_effect=RuntimeError("scan failed"),
        ):
            with pytest.raises(RuntimeError, match="scan failed"):
                reader.availability_groups(np.arange(len(reader)))

        assert reader._env is not None
        assert not reader._env.flags()["readahead"]
        assert reader[0]["coord"].shape == (6, 3)


def test_exact_scan_logs_only_on_node_local_rank_zero() -> None:
    """Nonzero local ranks suppress duplicate node-local scan progress."""
    raw = msgpack.packb(water_frame(natoms=6, seed=0), use_bin_type=True)
    with mock.patch.dict(os.environ, {"LOCAL_RANK": "1"}):
        with mock.patch.object(scalar_plans.log, "info") as log_info:
            index = scalar_plans._scan_availability_index(
                1,
                lambda _position: raw,
                {"forces": 1},
                "ranked.lmdb",
            )

    assert index.signature_count == 1
    log_info.assert_not_called()


def test_availability_groups_skip_an_empty_group(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "empty"), nframes=2)
    with closing(LmdbDataReader(path, ["O", "H"])) as reader:
        assert reader.availability_groups(np.array([], dtype=np.int64)) == []
    empty = LmdbTestData(path, ["O", "H"], max_frames=0, shuffle_test=False)
    assert list(empty.iter_test(chunk_atoms=6)) == []
