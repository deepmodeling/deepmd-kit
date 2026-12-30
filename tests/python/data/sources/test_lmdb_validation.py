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

from deepmd.data import random as dp_random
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
from deepmd.data.lmdb.validation import (
    LmdbTestData,
    LmdbTestDataNlocView,
)
from deepmd.data.sources import (
    get_neighbor_stat_data,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _create_mixed_nloc_lmdb,
    _make_frame,
)


def test_validation_frames_by_atom_count(tmp_path: Path) -> None:
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed"))
    data = LmdbTestData(path, type_map=["O", "H"], shuffle_test=False)
    data.add("energy", 1, high_prec=True)
    data.add("force", 3, atomic=True)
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
        [np.frombuffer(_make_frame(9, seed=i)["coords"]["data"]) for i in selected]
    ).astype(GLOBAL_NP_FLOAT_PRECISION)
    streamed = np.concatenate([c["coord"] for c in chunks])
    for result in (view.get_test()["coord"], streamed):
        assert result.dtype == GLOBAL_NP_FLOAT_PRECISION
        np.testing.assert_array_equal(result, expected)


def test_test_data_shuffle_uses_global_seed(tmp_path: Path) -> None:
    path = _create_mixed_nloc_lmdb(str(tmp_path / "shuffled"))
    previous = dp_random.get_state()
    try:
        dp_random.seed(123)
        first = LmdbTestData(path, ["O", "H"], shuffle_test=True)
        dp_random.seed(123)
        second = LmdbTestData(path, ["O", "H"], shuffle_test=True)
    finally:
        dp_random.set_state(previous)
    assert first.nloc_groups.keys() == second.nloc_groups.keys()
    assert not np.array_equal(first.nloc_groups[6], np.arange(4))
    for nloc, indices in first.nloc_groups.items():
        np.testing.assert_array_equal(indices, second.nloc_groups[nloc])


def test_neighbor_stat_data_interface(tmp_path: Path) -> None:
    """Geometry sampling respects the model type map and the frame limit."""
    path = _create_lmdb(str(tmp_path / "geometries.lmdb"), nframes=12)
    names = ["O", "H", "He"]
    data = get_neighbor_stat_data({"systems": path}, names)
    assert data.get_type_map() == names
    assert data.get_ntypes() == 3
    ((coord, atype, box, source),) = data.iter_neighbor_sets()
    assert path in source
    assert box.shape == (12, 9)
    assert coord.shape == (12, atype.shape[1] * 3)
    with closing(LmdbDataReader(path, names)) as reader:
        ((sample, _, _, _),) = reader.iter_neighbor_sets(max_frames=10)
        assert len(np.unique(sample, axis=0)) == len(sample) == 10


def test_probe_uses_batch_precision(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "precision"), nframes=1)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = _make_frame()
        frame["cells"]["data"] = (np.eye(3) * 1.00000001e-8).tobytes()
        txn.put(b"000000000000", msgpack.packb(frame, use_bin_type=True))
    with mock.patch.object(fields, "GLOBAL_NP_FLOAT_PRECISION", np.float32):
        data = LmdbTestData(path, ["O", "H"], shuffle_test=False)
        data.get_test()
        assert not data.pbc
    for dtype, periodic in [
        (np.float64, True),
        (np.float32, False),
        (np.float64, True),
    ]:
        data.add("box", 9, dtype=dtype)
        assert data.pbc == periodic
        assert data.get_test()["box"].dtype == dtype


def test_mixed_periodicity_is_rejected(tmp_path: Path) -> None:
    for missing, zero in ((0, False), (1, True)):
        path = _create_lmdb(str(tmp_path / f"mixed{missing}{zero}"), nframes=2)
        with lmdb.open(path) as env, env.begin(write=True) as txn:
            frame = _make_frame()
            if zero:
                frame["cells"]["data"] = bytes(len(frame["cells"]["data"]))
            else:
                del frame["cells"]
            txn.put(
                format(missing, "012d").encode(),
                msgpack.packb(frame, use_bin_type=True),
            )
        groups = list(
            get_neighbor_stat_data({"systems": path}, ["O", "H"]).iter_neighbor_sets()
        )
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
            frame = _make_frame(natoms=2, seed=index)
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
    data.add("hessian", 1, must=False, special_shape="hessian")
    data.add("force", 3, atomic=True, must=False)
    data.add("fparam", 1, must=False)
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
            frame = _make_frame(natoms=2, seed=index)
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
    data.add("grid", 3, must=True, special_shape="frame_major")
    grids = [chunk["grid"] for chunk in data.iter_test(chunk_atoms=10)]
    assert [g.shape for g in grids] == [(2, 15), (1, 15), (1, 18), (1, 18)]
    np.testing.assert_array_equal(np.concatenate([g[:, 0] for g in grids]), range(5))

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        reader.add_data_requirement(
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
