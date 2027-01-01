# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB frame ingestion, environment lifetime and model element mapping."""

import gc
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
    LmdbSource,
)
from deepmd.data.lmdb import source as lmdb_source
from deepmd.data.lmdb.prefetch import (
    LmdbBatchIterator,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.sampling import (
    LmdbBatchSampler,
    _LmdbBatchPlan,
)
from deepmd.data.lmdb.validation import (
    LmdbTestData,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _create_lmdb_with_system_ids,
    water_frame,
    write_lmdb,
)


@pytest.fixture
def path(tmp_path: Path) -> str:
    return _create_lmdb(str(tmp_path / "frames.lmdb"))


def test_unindexed_frames_are_read_on_demand(tmp_path: Path) -> None:
    """A missing key outside the requested window cannot affect its rows."""
    path = tmp_path / "sparse.lmdb"
    frames = [water_frame(i + 2, seed=i) for i in range(4)]
    frames[0].update(energies=0, find_forces=0)
    frames[2]["find_cells"] = 0
    frames[3].update(energies=None, find_energy=1, frame_mask=False, find_frame_mask=0)
    metadata = {"nframes": 4, "frame_idx_fmt": "03d", "type_map": ["O", "H"]}
    write_lmdb(path, metadata, frames)
    with lmdb.open(str(path)) as env, env.begin(write=True) as txn:
        txn.delete(b"001")

    keys = np.array([3, 0, 3])
    names = {
        name: (name,) for name in ("atype", "box", "force", "energy", "frame_mask")
    }
    with closing(LmdbSource(path)) as source:
        assert source.slot_counts is None and source.system_ids is None
        np.testing.assert_array_equal(source.read_slot_counts(keys), [5, 2, 5])
        first, second, third = source.read_records(keys, names)
        assert first["frame_mask"] is False and "energy" not in first
        assert second["energy"] == 0 and "force" not in second
        np.testing.assert_array_equal(first["force"], third["force"])
        with pytest.raises(ValueError, match=r"nonperiodic.*sparse.*frame 2"):
            list(source.read_records(np.array([2]), names))
        with pytest.raises(IndexError, match=r"frame 1.*001.*sparse"):
            source.read_slot_counts(np.array([1]))


def test_reader_standalone(path: str) -> None:
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        frame = reader[0]
        assert frame["coord"].dtype == GLOBAL_NP_FLOAT_PRECISION
        assert frame["atype"].dtype == np.int64
        assert {"box", "energy", "force", "natoms", "real_natoms_vec"} <= frame.keys()
        assert frame["find_energy"] == 1.0
        assert len(reader) == 10
        assert set(reader.nloc_groups) == {6}
        # Per-frame tables must stay compact even at millions of frames.
        assert isinstance(reader.frame_nlocs, np.ndarray)
        assert isinstance(reader.nloc_groups[6], np.ndarray)
        np.testing.assert_array_equal(reader.nloc_groups[6], np.arange(10))
        view = reader.test_data()
        assert np.shares_memory(view.nloc_groups[6], reader.nloc_groups[6])
        assert not view.nloc_groups[6].flags.writeable
        np.testing.assert_array_equal(reader.original_keys([4, 2, 4]), [4, 2, 4])


def test_requirements_are_rejected_after_the_first_decode(path: str) -> None:
    """Reader and worker layouts must agree on the active label set."""
    requirement = [DataRequirementItem("custom", ndof=1)]
    for consume in (
        lambda reader: reader[0],
        lambda reader: reader.decode_batch([0, 1]),
        lambda reader: reader.worker_decode_config(),
    ):
        with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
            reader.add_data_requirements(requirement)
            consume(reader)
            with pytest.raises(RuntimeError, match="before reading any frame"):
                reader.add_data_requirements(requirement)


def test_close_preserves_other_reader(path: str) -> None:
    """A failed open or the release of one reference leaves the other live."""
    first = LmdbDataReader(path, ["O", "H"])
    second = LmdbDataReader(f"{path}/.", ["O", "H"])
    first.close()
    assert first.closed
    assert second[0]["coord"].shape == (6, 3)
    with (
        mock.patch.object(
            lmdb_source.LmdbIndex,
            "read",
            side_effect=RuntimeError("metadata unreadable"),
        ),
        pytest.raises(RuntimeError, match="metadata unreadable"),
    ):
        LmdbTestData(path, type_map=["O", "H"])
    gc.collect()
    assert "coord" in second[0]
    second.close()
    assert second.closed
    with pytest.raises(RuntimeError, match="closed LMDB reader"):
        second[0]


def test_readahead_follows_the_access_pattern(path: str, tmp_path: Path) -> None:
    """Metadata and validation are sequential. Shuffled training reads are random."""
    train = _create_lmdb(str(tmp_path / "train"))
    test = _create_lmdb(str(tmp_path / "test"))
    with mock.patch.object(lmdb, "open", wraps=lmdb.open) as opened:
        with closing(LmdbSource(Path(path))):
            assert [call.kwargs["readahead"] for call in opened.call_args_list] == [
                True,
                False,
            ]
    with mock.patch.object(lmdb, "open", wraps=lmdb.open) as opened:
        with closing(LmdbDataReader(train, ["O", "H"])):
            assert not opened.call_args.kwargs["readahead"]
            opened.reset_mock()
            shared = LmdbTestData(train, ["O", "H"], shuffle_test=False)
            opened.assert_not_called()
        assert shared.get_test()["coord"].shape[0] == 10
        LmdbTestData(test, ["O", "H"], shuffle_test=False)
        assert opened.call_args.kwargs["readahead"]


def test_remapping_preserves_element_identity(path: str, tmp_path: Path) -> None:
    """A model type map changes only frames with a named source type map."""
    named = _create_lmdb_with_system_ids(
        str(tmp_path / "named"), [2], type_map=["O", "H"]
    )
    for source, names, expected in (
        (path, ["H", "O"], [0, 0, 1, 1, 1, 1]),
        (named, ["O", "H"], [0, 0, 1, 1, 1, 1]),
        (named, ["H", "O"], [1, 1, 0, 0, 0, 0]),
        (named, ["C", "O", "H"], [1, 1, 2, 2, 2, 2]),
    ):
        with closing(LmdbDataReader(source, names)) as reader:
            frame = reader[0]
            np.testing.assert_array_equal(frame["atype"], expected)
            np.testing.assert_array_equal(frame["natoms"][2:], np.bincount(expected))
        data = LmdbTestData(source, names, shuffle_test=False)
        np.testing.assert_array_equal(data.get_test()["type"][0], expected)


def _subset_frames(
    path: Path, last_types: tuple[float, float] = (2, 2), box_kind: str = "cells"
) -> str:
    """Build two frames with a sparse source type map and a virtual atom."""
    meta = {
        "nframes": 2,
        "frame_idx_fmt": "012d",
        "type_map": ["O", "He", "H"],
        "frame_nlocs": [3, 3],
        "system_info": {"natoms": [1, 0, 1]},
    }
    with lmdb.open(str(path)) as env, env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(meta))
        for index, last in enumerate(last_types):
            frame = water_frame(3, seed=index)
            types = np.array([0, -1, last])
            frame["atom_types"].update(type=types.dtype.str, data=types.tobytes())
            if index == 0:
                if box_kind == "box":
                    frame["box"] = frame.pop("cells")
                elif box_kind == "zero":
                    frame["cells"]["data"] = np.zeros((3, 3)).tobytes()
                elif box_kind == "missing":
                    del frame["cells"]
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))
    return str(path)


def test_unused_elements_allow_a_reordered_model_subset(tmp_path: Path) -> None:
    path = _subset_frames(tmp_path / "subset")
    with closing(LmdbDataReader(path, ["H", "O"], batch_size=2)) as reader:
        frame = reader[0]
        np.testing.assert_array_equal(frame["atype"], [1, -1, 0])
        np.testing.assert_array_equal(frame["natoms"], [3, 3, 1, 1])
        batch = reader.decode_batch([0, 1])
        np.testing.assert_array_equal(batch["atype"], [[1, -1, 0], [1, -1, 0]])
        test_data = LmdbTestData(path, type_map=["H", "O"], shuffle_test=False)
        np.testing.assert_array_equal(test_data.get_test()["type"], batch["atype"])
    original_types = LmdbTestData(path, shuffle_test=False)
    np.testing.assert_array_equal(
        original_types.get_test()["type"], [[0, -1, 2], [0, -1, 2]]
    )


def test_element_validation_follows_batch_selection(tmp_path: Path) -> None:
    """Only selected frames need model support, including in worker processes."""
    names = ["H", "O"]

    class SelectedFrames(LmdbBatchSampler):
        def _build_pass(self) -> _LmdbBatchPlan:
            return _LmdbBatchPlan(
                np.array([1, 1, 1, 0]), np.array([0, 2, 4]), np.arange(2)
            )

    path = _subset_frames(tmp_path / "unsupported_first", (1, 2))
    with closing(LmdbDataReader(path, names, batch_size=2)) as reader:
        for workers in (0, 2):
            with closing(
                LmdbBatchIterator(reader, SelectedFrames(reader), num_workers=workers)
            ) as batches:
                np.testing.assert_array_equal(
                    next(batches)["atype"], [[1, -1, 0], [1, -1, 0]]
                )
                with pytest.raises(ValueError, match=r"frame 0.*He.*model type_map"):
                    next(batches)
        with pytest.raises(ValueError, match=r"frame 0.*He.*model type_map"):
            reader.decode_batch([0])

    path = _subset_frames(tmp_path / "unsupported_last", (2, 1))
    error = "frame 1.*He.*model type_map"
    with closing(LmdbDataReader(path, names, batch_size=2)) as reader:
        np.testing.assert_array_equal(reader[0]["atype"], [1, -1, 0])
        with pytest.raises(ValueError, match=error):
            reader[1]
        with pytest.raises(ValueError, match=error):
            reader.decode_batch([0, 1])
    with pytest.raises(ValueError, match=error):
        LmdbTestData(path, names, shuffle_test=False).get_test()
    selected = LmdbTestData(path, names, shuffle_test=False, max_frames=1)
    np.testing.assert_array_equal(selected.get_test()["type"], [[1, -1, 0]])

    for bad in (3, 0.5, -0.5):
        invalid = _subset_frames(tmp_path / f"invalid_{bad}", (2, bad))
        with closing(LmdbDataReader(invalid, ["O", "He", "H"])) as reader:
            np.testing.assert_array_equal(reader[0]["atype"], [0, -1, 2])
            with pytest.raises(ValueError, match=r"frame 1.*integer indices"):
                reader[1]


def test_unnamed_type_indices_follow_the_model_domain(tmp_path: Path) -> None:
    path = _subset_frames(tmp_path / "unnamed", (1, 2))
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        del meta["type_map"]
        txn.put(b"__metadata__", msgpack.packb(meta))
    with closing(LmdbDataReader(path, None)) as reader:
        np.testing.assert_array_equal(reader[1]["atype"], [0, -1, 2])
    data = LmdbTestData(path, ["H", "O"], shuffle_test=False)
    with closing(LmdbDataReader(path, ["H", "O"])) as reader:
        for read, key in (
            (reader.decode_batch, "atype"),
            (data.get_test_by_indices, "type"),
        ):
            np.testing.assert_array_equal(read([0])[key], [[0, -1, 1]])
            with pytest.raises(ValueError, match=r"frame 1.*integer indices"):
                read([1])


def test_testdata_probe_ignores_unsupported_first_frame(tmp_path: Path) -> None:
    """PBC discovery is independent of element validation and frame selection."""
    for kind in ("cells", "box", "zero", "missing"):
        path = _subset_frames(tmp_path / kind, (1, 2), box_kind=kind)
        data = LmdbTestData(path, type_map=["H", "O"], shuffle_test=False)
        assert data.pbc == (kind in ("cells", "box"))
        if data.pbc:
            np.testing.assert_array_equal(
                data.get_test_by_indices([1])["type"], [[1, -1, 0]]
            )
        else:
            with pytest.raises(ValueError, match="periodic and nonperiodic"):
                data.get_test_by_indices([1])
        with pytest.raises(ValueError, match=r"frame 0.*He.*model type_map"):
            data.get_test_by_indices([0])


def test_compact_dipoles_follow_selected_model_types(tmp_path: Path) -> None:
    """Selected sites change position across frames with the same atom count."""
    path = _subset_frames(tmp_path / "compact_labels")
    with lmdb.open(path) as database, database.begin(write=True) as txn:
        for i, types in enumerate(([0, -1, 2], [2, -1, 0])):
            key = f"{i:012d}".encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            frame["atom_types"]["data"] = np.array(types, dtype="<i8").tobytes()
            frame["atomic_dipole"] = {
                "type": "<f8",
                "data": (np.arange(3.0) + i * 3).tobytes(),
            }
            txn.put(key, msgpack.packb(frame))
    data = LmdbTestData(path, ["H", "O"], shuffle_test=False)
    data.add_data_requirements(
        [
            DataRequirementItem(
                "atom_dipole",
                3,
                atomic=True,
                type_sel=[1],
                output_natoms_for_type_sel=True,
            )
        ]
    )
    np.testing.assert_array_equal(
        data.get_test()["atom_dipole"],
        [[0, 1, 2, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 3, 4, 5]],
    )
