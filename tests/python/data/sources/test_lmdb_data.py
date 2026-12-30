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
    validation,
)
from deepmd.data.lmdb.prefetch import (
    LmdbBatchIterator,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.validation import (
    LmdbTestData,
)
from deepmd.data.paths import (
    is_lmdb,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _create_lmdb_with_system_ids,
    _make_frame,
)


@pytest.fixture
def path(tmp_path: Path) -> str:
    return _create_lmdb(str(tmp_path / "frames.lmdb"))


def test_reader_standalone(path: str) -> None:
    assert is_lmdb(path)
    assert is_lmdb("something.lmdb")
    assert not is_lmdb("/some/npy/system")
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
        assert isinstance(reader._retained_keys, np.ndarray)
        assert isinstance(reader.nloc_groups[6], np.ndarray)
        np.testing.assert_array_equal(reader.nloc_groups[6], np.arange(10))


def test_requirements_are_rejected_after_the_first_decode(path: str) -> None:
    """Reader and worker layouts must agree on the active label set."""
    requirement = [DataRequirementItem("custom", ndof=1)]
    for consume in (
        lambda reader: reader[0],
        lambda reader: reader.decode_batch([0, 1]),
        lambda reader: reader.worker_decode_config(),
    ):
        with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
            reader.add_data_requirement(requirement)
            consume(reader)
            with pytest.raises(RuntimeError, match="before reading any frame"):
                reader.add_data_requirement(requirement)


def test_close_preserves_other_reader(path: str) -> None:
    """A failed open or the release of one reference leaves the other live."""
    first = LmdbDataReader(path, ["O", "H"])
    second = LmdbDataReader(f"{path}/.", ["O", "H"])
    first.close()
    assert first.closed
    assert second[0]["coord"].shape == (6, 3)
    with (
        mock.patch.object(
            validation,
            "_read_metadata_of",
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


def test_readahead_follows_the_access_pattern(path: str) -> None:
    """Metadata and validation are sequential. Shuffled training reads are random."""
    with mock.patch.object(lmdb, "open", wraps=lmdb.open) as opened:
        with closing(LmdbDataReader(path, ["O", "H"])) as reader:
            assert len(reader) == 10
        LmdbTestData(path, type_map=["O", "H"], shuffle_test=False)
    assert [call.kwargs["readahead"] for call in opened.call_args_list] == [
        True,
        False,
        True,
        True,
    ]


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
    path: Path, last_types: tuple[int, int] = (2, 2), box_kind: str = "cells"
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
            frame = _make_frame(3, seed=index)
            frame["atom_types"]["data"] = np.array([0, -1, last], dtype="<i8").tobytes()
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
    path = _subset_frames(tmp_path / "unsupported_first", (1, 2))
    with closing(LmdbDataReader(path, names, batch_size=2)) as reader:
        for workers in (0, 2):
            with closing(
                LmdbBatchIterator(reader, [[1, 1], [1, 0]], num_workers=workers)
            ) as batches:
                np.testing.assert_array_equal(
                    next(batches)["atype"], [[1, -1, 0], [1, -1, 0]]
                )
                assert batches.started == (workers == 2)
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

    invalid = _subset_frames(tmp_path / "out_of_range", (2, 3))
    with closing(LmdbDataReader(invalid, names)) as reader, pytest.raises(IndexError):
        reader[1]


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
    data.add(
        "atom_dipole", 3, atomic=True, type_sel=[1], output_natoms_for_type_sel=True
    )
    np.testing.assert_array_equal(
        data.get_test()["atom_dipole"],
        [[0, 1, 2, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 3, 4, 5]],
    )
