# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB validation views, bounded frame streaming and geometry sampling."""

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

from deepmd import (
    sampling_rng,
)
from deepmd.data.batch import (
    frame_label,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb import (
    fields,
    validation,
)
from deepmd.data.lmdb.fields import (
    decode_lmdb_frame,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.lmdb.validation import (
    LmdbTestData,
    LmdbTestDataNlocView,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.data.lmdb import (
    _array,
    _create_lmdb,
    _create_mixed_nloc_lmdb,
    water_frame,
    write_lmdb,
)

pytestmark = pytest.mark.usefixtures("preserve_data_rng")


def test_validation_frames_by_atom_count(tmp_path: Path) -> None:
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed"))
    data = LmdbTestData(path, type_map=["O", "H"], shuffle_test=False)
    data.add_data_requirements(
        [
            DataRequirementItem("energy", 1, high_prec=True),
            DataRequirementItem("force", 3, atomic=True),
        ]
    )
    assert set(data.nloc_groups) == {6, 9, 12}
    for nloc, size in ((6, 4), (9, 4), (12, 2)):
        batch = LmdbTestDataNlocView(data, nloc).get_test()
        assert batch["coord"].shape == (size, nloc * 3)
        assert batch["box"].shape == (size, 9)
        assert batch["type"].shape == (size, nloc)
        assert batch["force"].shape == (size, nloc * 3)
        assert batch["energy"].shape == (size, 1)
        assert batch["find_energy"] == batch["find_force"] == 1.0
        assert batch.get("find_atom_pref", 0.0) == 0.0
    assert data.get_test()["coord"].shape == (4, 18)
    with pytest.raises(ValueError):
        data.get_test(nloc=999)

    # Reversed, noncontiguous indices expose selection and order errors.
    selected = data.nloc_groups[9][::-2]
    view = LmdbTestDataNlocView(data, 9, frame_indices=selected)
    chunks = list(view.iter_test(chunk_atoms=9))
    assert len(chunks) == len(selected)
    expected = np.stack(
        [np.frombuffer(water_frame(9, seed=i)["coords"]["data"]) for i in selected]
    ).astype(GLOBAL_NP_FLOAT_PRECISION)
    streamed = np.concatenate([c["coord"] for c in chunks])
    for result in (view.get_test()["coord"], streamed):
        assert result.dtype == GLOBAL_NP_FLOAT_PRECISION
        np.testing.assert_array_equal(result, expected)


def test_test_data_shuffle_uses_global_seed(tmp_path: Path) -> None:
    path = _create_mixed_nloc_lmdb(str(tmp_path / "shuffled"))
    sampling_rng.seed(123)
    first = LmdbTestData(path, ["O", "H"], shuffle_test=True)
    sampling_rng.seed(123)
    second = LmdbTestData(path, ["O", "H"], shuffle_test=True)
    assert first.nloc_groups.keys() == second.nloc_groups.keys()
    assert not np.array_equal(first.nloc_groups[6], np.arange(4))
    for nloc, indices in first.nloc_groups.items():
        np.testing.assert_array_equal(indices, second.nloc_groups[nloc])


def test_neighbor_stat_data_interface(tmp_path: Path) -> None:
    """Geometry sampling respects the model type map and the frame limit."""
    frames = []
    for i in range(12):
        frame = water_frame(seed=i)
        coord = np.zeros((6, 3))
        coord[:, 0] = i * 0.1 + np.arange(6)
        if i < 2:
            coord[1] = coord[0]
        frame["coords"] = _array(coord)
        frame["energies"] = _array(np.zeros(2))
        frames.append(frame)
    path = write_lmdb(
        tmp_path / "geometries.lmdb",
        {
            "type_map": ["O", "H"],
            "nframes": len(frames),
            "frame_idx_fmt": "012d",
            "system_info": {"natoms": [2, 4]},
        },
        frames,
    )
    names = ["H", "O", "He"]
    data = DataSelection({"systems": path, "min_pair_dist": 0.9}).neighbor_data(names)
    (reader,) = data.sources
    with closing(reader):
        reader.set_frame_transform(
            mock.Mock(side_effect=AssertionError("unexpected transform"))
        )
        assert data.get_type_map() == names
        assert data.get_ntypes() == 3
        ((coord, atype, box, source),) = data.iter_neighbor_sets()
        assert path in source
        assert box.shape == (10, 9)
        np.testing.assert_allclose(coord[:, 0], np.arange(2, 12) * 0.1)
        np.testing.assert_array_equal(atype, np.tile([1, 1, 0, 0, 0, 0], (10, 1)))
        ((sample, _, _, _),) = reader.iter_neighbor_sets(max_frames=8)
        assert len(np.unique(sample, axis=0)) == 8
        assert np.isin(sample[:, 0], coord[:, 0]).all()
        reader.add_data_requirements([DataRequirementItem("energy", 2)])


def test_probe_uses_batch_precision(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "precision"), nframes=1)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = water_frame()
        frame["cells"]["data"] = (np.eye(3) * 1.00000001e-8).tobytes()
        txn.put(b"000000000000", msgpack.packb(frame, use_bin_type=True))
    with mock.patch.object(fields, "GLOBAL_NP_FLOAT_PRECISION", np.float32):
        data = LmdbTestData(path, ["O", "H"], shuffle_test=False)
        data.get_test()
        assert not data.pbc
    view = LmdbTestDataNlocView(data, 6)
    for dtype, periodic in [
        (np.float64, True),
        (np.float32, False),
        (np.float64, True),
    ]:
        req = [DataRequirementItem("box", 9, dtype=dtype)]
        bound = view.for_evaluation(req)
        data.add_data_requirements(req)
        for selected in (data, bound):
            assert selected.pbc == periodic
            assert selected.get_test()["box"].dtype == dtype


def test_mixed_periodicity_is_rejected(tmp_path: Path) -> None:
    for missing, zero in ((0, False), (1, True)):
        path = _create_lmdb(str(tmp_path / f"mixed{missing}{zero}"), nframes=2)
        with lmdb.open(path) as env, env.begin(write=True) as txn:
            frame = water_frame()
            if zero:
                frame["cells"]["data"] = bytes(len(frame["cells"]["data"]))
            else:
                del frame["cells"]
            txn.put(
                format(missing, "012d").encode(),
                msgpack.packb(frame, use_bin_type=True),
            )
        data = DataSelection({"systems": path}).neighbor_data(["O", "H"])
        groups = list(data.iter_neighbor_sets())
        periodic = [box is not None for _, _, box, _ in groups]
        assert periodic == [missing != 0, missing != 1]
        for coord, _, _, _ in groups:
            assert len(coord) == 1
        data = LmdbTestData(path, ["O", "H"], shuffle_test=False)
        with pytest.raises(ValueError, match="periodic and nonperiodic"):
            data.get_test()
        with pytest.raises(ValueError, match="periodic and nonperiodic"):
            list(data.iter_test(chunk_atoms=6))
        for indices in ([1], [0, 1]):
            with pytest.raises(ValueError, match="periodic and nonperiodic"):
                data.get_test_by_indices(indices)


def test_optional_hessian_runs_follow_selected_frames(tmp_path: Path) -> None:
    """Budget and label availability bound runs in sampled order."""
    path = _create_lmdb(str(tmp_path / "hessian"), nframes=7, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
        meta["frame_nlocs"] = [2] * 7
        txn.put(b"__metadata__", msgpack.packb(meta))
        for index in range(6):
            frame = water_frame(natoms=2, seed=index)
            frame["hessian"] = {
                "type": "<f8",
                "shape": (6, 6),
                "data": np.full((6, 6), float(index)).tobytes(),
            }
            frame["find_hessian"] = float(index != 1)
            if index == 3:
                frame["find_force"] = 0.0
            if index == 4:
                frame["fparam"] = frame["energies"]
            txn.put(format(index, "012d").encode(), msgpack.packb(frame))
    data = LmdbTestData(path, ["O", "H"], shuffle_test=False)
    direct = list(data.iter_test(chunk_atoms=20, frame_indices=[2, 3, 4, 5, 1, 6]))
    assert [len(chunk["type"]) for chunk in direct] == [1, 1, 1, 1, 2]
    assert [chunk["hessian"][0, 0] for chunk in direct[:-1]] == [2, 3, 4, 5]
    assert "hessian" not in direct[-1]
    data.add_data_requirements(
        [
            DataRequirementItem("hessian", 1, special_shape="hessian"),
            DataRequirementItem("force", 3, atomic=True),
            DataRequirementItem("fparam", 1),
        ]
    )
    view = LmdbTestDataNlocView(data, 2, [5, 5, 4, 3, 2, 1, 6, 0])
    with mock.patch.object(
        validation, "decode_lmdb_frame", wraps=decode_lmdb_frame
    ) as decode:
        chunks = view.iter_test(chunk_atoms=20, numb_test=7)
        first = next(chunks)
        assert decode.call_count == 1
        runs = [first, *chunks]
        assert decode.call_count == 7
    assert [len(run["type"]) for run in runs] == [1, 1, 1, 1, 1, 2]
    assert "hessian" not in runs[-1]
    # A model with a mandatory matrix output pays its cost without a label.
    sizes = [
        len(chunk["type"])
        for chunk in view.iter_test(chunk_atoms=20, numb_test=7, hessian_output=True)
    ]
    assert sizes == [1] * 7

    runs = list(view.iter_test(chunk_atoms=1_000_000, numb_test=7))
    assert [run["find_hessian"] for run in runs] == [1, 1, 1, 1, 0]
    assert [run["find_force"] for run in runs] == [1, 1, 0, 1, 1]
    assert [run["find_fparam"] for run in runs] == [0, 1, 0, 0, 0]
    np.testing.assert_allclose(runs[1]["fparam"], runs[1]["energy"])
    np.testing.assert_array_equal(
        np.concatenate([run["hessian"][:, 0] for run in runs[:-1]]),
        [5, 5, 4, 3, 2],
    )


def test_frame_major_runs_use_the_selected_grid_extent(tmp_path: Path) -> None:
    """Grid size bounds each chunk and distinguishes incompatible frames."""
    path = _create_lmdb(str(tmp_path / "grid"), nframes=5, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, points in enumerate((5, 5, 5, 6, 6)):
            frame = water_frame(natoms=2, seed=index)
            frame["grid"] = {
                "type": "<f8",
                "shape": (points, 3) if index else (points * 3,),
                "data": np.full((points, 3), float(index)).tobytes(),
            }
            count = points if index != 4 else 1
            frame["density"] = {
                "type": "<f8",
                "shape": (count,),
                "data": np.full(count, float(index)).tobytes(),
            }
            txn.put(format(index, "012d").encode(), msgpack.packb(frame))
    data = LmdbTestData(path, ["O", "H"], shuffle_test=False)
    data.add_data_requirements(
        [DataRequirementItem("grid", 3, must=True, special_shape="frame_major")]
    )
    energy = LmdbTestDataNlocView(data, 2).for_evaluation(
        [DataRequirementItem("energy", 1)]
    )
    (chunk,) = energy.iter_test(chunk_atoms=10)
    assert chunk["energy"].shape == (5, 1)
    assert "density" not in chunk and "grid" not in chunk
    grids = [chunk["grid"] for chunk in data.iter_test(chunk_atoms=10)]
    assert [g.shape for g in grids] == [(2, 15), (1, 15), (1, 18), (1, 18)]
    np.testing.assert_array_equal(np.concatenate([g[:, 0] for g in grids]), range(5))

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        reader.add_data_requirements(
            [
                DataRequirementItem(key, width, must=True, special_shape="frame_major")
                for key, width in (("grid", 3), ("density", 1))
            ]
        )
        batch = reader.decode_batch([1, 0])
        assert batch["grid"].shape == (2, 5, 3)
        assert batch["density"].shape == (2, 5, 1)
        np.testing.assert_array_equal(batch["density"][:, 0, 0], [1, 0])
        with pytest.raises(ValueError, match="inconsistent extents"):
            reader.decode_batch([4])


def test_type_property_cannot_replace_element_indices(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "labels"), nframes=1, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = water_frame(2)
        frame["type"] = _array(np.array([99.0]))
        txn.put(b"000000000000", msgpack.packb(frame))
    direct = LmdbTestData(path, shuffle_test=False)
    for requirements in (None, [], [frame_label("type", 1)]):
        data = direct if requirements is None else direct.for_evaluation(requirements)
        for batch in (data.get_test(), next(data.iter_test(chunk_atoms=2))):
            np.testing.assert_array_equal(
                batch["type"], np.array([[0, 1]], dtype=np.int64), strict=True
            )
            if requirements:
                assert batch["label:type"].item() == 99.0
            if requirements == []:
                assert set(batch) == {"type", "coord", "box"}


@pytest.mark.parametrize(
    ("column", "key", "shape"),
    [("forces", "force", (2, 3)), ("atomic_virial", "atom_virial", (1, 3, 3))],
)
def test_atomic_component_axes_are_checked_before_reshaping(
    tmp_path: Path, column: str, key: str, shape: tuple[int, ...]
) -> None:
    path = _create_lmdb(str(tmp_path / "axes"), nframes=5, natoms=shape[0])
    label = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i, value in enumerate(
            (label, label[None], label.ravel(), label.reshape(1, -1), label.T)
        ):
            frame = water_frame(shape[0])
            frame[column] = _array(value)
            txn.put(f"{i:012d}".encode(), msgpack.packb(frame))
    with closing(LmdbDataReader(path, None)) as reader:
        reader.add_data_requirements(
            [DataRequirementItem(key, label.size // shape[0], atomic=True)]
        )
        for read in (reader.decode_batch, reader.test_data().get_test_by_indices):
            valid = read([0, 1, 2, 3])[key].reshape(4, *shape)
            np.testing.assert_array_equal(valid, np.broadcast_to(label, valid.shape))
            with pytest.raises(ValueError, match=rf"{key}.*frame 4.*expects shape"):
                read([4])


def test_invalid_real_coordinates_and_periodic_cells(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "geometry"), nframes=4, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i in range(4):
            frame = water_frame(2)
            if i < 2:
                frame["coords"] = _array(
                    np.array([[1.0, 2.0, 3.0], [np.nan, 0.0, 0.0]])
                )
                if i == 0:
                    frame["atom_types"] = _array(np.array([0, -1]))
            else:
                frame["cells"] = _array(
                    np.diag([7.0, 7.0, 0.0]) if i == 2 else np.zeros((3, 3))
                )
            txn.put(f"{i:012d}".encode(), msgpack.packb(frame))
    with closing(LmdbDataReader(path, None)) as reader:
        for read in (reader.decode_batch, reader.test_data().get_test_by_indices):
            np.testing.assert_array_equal(
                read([0])["coord"].reshape(2, 3)[0], [1.0, 2.0, 3.0]
            )
            with pytest.raises(ValueError, match=r"Non-finite coordinates.*frame 1"):
                read([0, 1])
            with pytest.raises(ValueError, match=r"Singular LMDB cell.*frame 2"):
                read([0, 2])
        np.testing.assert_array_equal(reader.decode_batch([3])["box"], 0.0)


def test_missing_structure_names_original_frame(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "incomplete"), nframes=3)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["frame_nlocs"] = [6] * 3
        txn.put(b"__metadata__", msgpack.packb(meta))
        for index, key in enumerate(("coords", "atom_types"), start=1):
            frame = water_frame(seed=index)
            del frame[key]
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))
    data = LmdbTestData(path, ["O", "H"], shuffle_test=False)
    with closing(LmdbDataReader(path, ["O", "H"])) as reader:
        for index, key in enumerate(("coord", "atype"), start=1):
            reason = f"{key}.*frame {index}.*incomplete"
            for read in (reader.decode_batch, data.get_test_by_indices):
                for rows in ([0, index], [index, 0]):
                    with pytest.raises(ValueError, match=reason):
                        read(rows)


@pytest.fixture
def mixed_missing(tmp_path: Path) -> str:
    """A real zero, an absent energy, a masked force and a missing frame."""
    path = _create_lmdb(str(tmp_path / "mixed_missing.lmdb"), nframes=4, natoms=6)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
        meta["frame_nlocs"] = [6] * 4
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))

        zero_frame = water_frame(natoms=6, seed=0)
        zero_frame["energies"]["data"] = np.array([0.0], dtype=np.float64).tobytes()
        zero_frame["forces"]["data"] = np.zeros((6, 3), dtype=np.float64).tobytes()
        txn.put(b"000000000000", msgpack.packb(zero_frame, use_bin_type=True))

        no_energy = water_frame(natoms=6, seed=1)
        del no_energy["energies"]
        txn.put(b"000000000001", msgpack.packb(no_energy, use_bin_type=True))

        masked_force = water_frame(natoms=6, seed=2)
        masked_force["energies"]["data"] = np.array([-5.0], dtype=np.float64).tobytes()
        masked_force["find_force"] = 0.0
        txn.put(b"000000000002", msgpack.packb(masked_force, use_bin_type=True))

        # Remove frame 3 entirely to separate missing records from missing labels.
        txn.delete(b"000000000003")

    return path


def test_missing_labels_and_true_zeros(mixed_missing: str) -> None:
    optional_reqs = [
        DataRequirementItem("energy", 1, high_prec=True, default=7.0),
        DataRequirementItem("force", 3, atomic=True, default=9.0),
    ]
    with closing(LmdbDataReader(mixed_missing, ["O", "H"])) as reader:
        reader.add_data_requirements(optional_reqs, select_fields=True)
        for read in (reader.decode_batch, reader.test_data().get_test_by_indices):
            batch = read([0, 1, 2])
            np.testing.assert_array_equal(batch["find_energy"], [1.0, 0.0, 1.0])
            np.testing.assert_array_equal(batch["find_force"], [1.0, 1.0, 0.0])
            np.testing.assert_array_equal(batch["energy"].ravel(), [0.0, 7.0, -5.0])
            force = batch["force"].reshape(3, 6, 3)
            np.testing.assert_array_equal(force[0], 0.0)
            np.testing.assert_array_equal(force[2], 9.0)

    direct = LmdbTestData(mixed_missing, ["O", "H"], shuffle_test=False)
    direct.add_data_requirements(
        [DataRequirementItem("energy", 1, must=True, high_prec=True)]
    )
    assert direct.get_test_by_indices([0])["energy"].item() == 0.0
    with pytest.raises(
        RuntimeError, match=r"energy.*frame 1.*mixed_missing\.lmdb.*field is absent"
    ):
        direct.get_test_by_indices([1])


def test_validation_stream_survives_training_reader_close(mixed_missing: str) -> None:
    with closing(LmdbDataReader(mixed_missing, ["O", "H"])) as reader:
        reader.add_data_requirements(
            [
                DataRequirementItem("energy", 1),
                DataRequirementItem("force", 3, atomic=True),
            ]
        )
        stream = reader.test_data().iter_test(chunk_atoms=6, frame_indices=[0, 1, 2])
        first = next(stream)
        assert first["find_energy"] == 1.0
        assert first["energy"].item() == 0.0
        assert reader.decode_batch([0, 2])["coord"].shape == (2, 6, 3)
    rest = list(stream)
    assert [len(chunk["type"]) for chunk in rest] == [1, 1]
    assert rest[0]["find_energy"] == 0.0
    assert rest[1]["find_force"] == 0.0


def test_missing_frame_reports_original_key(mixed_missing: str) -> None:
    missing_pattern = (
        r"LMDB frame 3 \(key '000000000003'\) not found in '.*mixed_missing\.lmdb'"
    )
    with closing(LmdbDataReader(mixed_missing, ["O", "H"])) as reader:
        with pytest.raises(IndexError, match=missing_pattern):
            reader[3]
        with pytest.raises(IndexError, match=missing_pattern):
            reader.decode_batch([0, 3])
        with pytest.raises(IndexError, match=missing_pattern):
            list(reader.test_data().iter_test(chunk_atoms=24))

    with closing(
        LmdbDataSystem(mixed_missing, ["O", "H"], batch_size=4, seed=0, num_workers=2)
    ) as data_system:
        data_system.add_data_requirements([DataRequirementItem("energy", 1)])
        with pytest.raises(IndexError, match=missing_pattern):
            data_system.get_batch()


@pytest.mark.parametrize("with_table", [True, False])
def test_missing_first_key_preserves_pbc_probe_and_fails_when_selected(
    tmp_path: Path, with_table: bool
) -> None:
    """A missing first record cannot clear periodicity or disappear from selection."""
    path = _create_lmdb(str(tmp_path / f"first_missing_{with_table}.lmdb"), nframes=3)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
        if with_table:
            meta["frame_nlocs"] = [6, 6, 6]
        else:
            meta["system_info"] = {}
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
        txn.delete(b"000000000000")

    missing_pattern = (
        rf"LMDB frame 0 \(key '000000000000'\) not found in "
        rf"'.*first_missing_{with_table}\.lmdb'"
    )
    if not with_table:
        # Grouping by slot count must read the missing key before any draw.
        for reader in (LmdbDataReader, LmdbTestData):
            with pytest.raises(IndexError, match=missing_pattern):
                reader(path, ["O", "H"])
        return
    data = LmdbTestData(path, ["O", "H"], shuffle_test=False)
    assert data.pbc
    assert data.get_test_by_indices([1, 2])["coord"].shape == (2, 18)
    with pytest.raises(IndexError, match=missing_pattern):
        data.get_test()
    with pytest.raises(IndexError, match=missing_pattern):
        list(data.iter_test(chunk_atoms=18))
    with pytest.raises(IndexError, match=missing_pattern):
        data.get_test_by_indices([0, 1])

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        reader.add_data_requirements(
            [DataRequirementItem("energy", 1)], select_fields=True
        )
        assert reader.decode_batch([1, 2])["coord"].shape == (2, 6, 3)
        with pytest.raises(IndexError, match=missing_pattern):
            reader.decode_batch([0, 1])
