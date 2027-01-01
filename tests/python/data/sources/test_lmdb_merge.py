# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transactional LMDB merges, label reindexing and destination safety."""

import logging
import os
import subprocess
import sys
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

from deepmd.data.lmdb import (
    storage,
)
from deepmd.data.lmdb.batch import (
    LmdbTestData,
)
from deepmd.data.lmdb.merge import (
    merge_lmdb,
)
from deepmd.data.lmdb.source import (
    LmdbIndex,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.train.sampling.lmdb.plan import (
    LmdbDataReader,
)
from tests.cases.sources.lmdb import (
    _create_lmdb,
    water_frame,
    write_lmdb,
)


def _metadata(path: str) -> dict:
    with lmdb.open(path, readonly=True, lock=False) as env, env.begin() as txn:
        return msgpack.unpackb(txn.get(b"__metadata__"))


def _merge_source(target: Path, *, reverse: bool = False, legacy: bool = False) -> str:
    """Reverse the signature table and leave a missing frame in the second input."""
    rows = [["energy"], ["force"]]
    ids = [0, 1]
    if reverse:
        rows.reverse()
        ids = [1, 0, 1]
    natoms = 3 if reverse else 6
    path = _create_lmdb(str(target), nframes=len(ids), natoms=natoms)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for j, index in enumerate(ids):
            key = f"{j:012d}".encode()
            if reverse and j == 0:
                txn.delete(key)
                continue
            frame = water_frame(natoms, seed=j)
            del frame["forces" if rows[index] == ["energy"] else "energies"]
            txn.put(key, msgpack.packb(frame))
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["type_map"] = ["O", "H"]
        if not legacy:
            meta["label_availability"] = {
                "version": 1,
                "signatures": rows,
                "frame_ids": bytes(ids),
            }
        txn.put(b"__metadata__", msgpack.packb(meta))
    return path


@pytest.mark.cpu_ci
def test_dpdata_import_order(tmp_path: Path) -> None:
    """Importing dpdata must preserve byte-keyed arrays and mixed frame widths."""
    sources = []
    for width in (2, 3):
        frame = water_frame(width)
        types = (np.arange(width) % 2).astype(">i4")
        frame["atom_types"] = {
            b"nd": True,
            b"type": types.dtype.str,
            b"shape": types.shape,
            b"data": types.tobytes(),
        }
        metadata = {
            "nframes": 2,
            "frame_idx_fmt": "d",
            "type_map": ["O", "H"],
        }
        sources.append(write_lmdb(tmp_path / str(width), metadata, [frame] * 2))
    script = """
import sys
from contextlib import closing
if sys.argv[1] == "before":
    import dpdata
from deepmd.data.lmdb.merge import merge_lmdb
from deepmd.train.sampling.lmdb.plan import LmdbDataReader
if sys.argv[1] == "after":
    import dpdata

with closing(LmdbDataReader(sys.argv[2], None, batch_size="filter:2")) as reader:
    assert reader.frame_nlocs.tolist() == [2, 2]
output = merge_lmdb(sys.argv[2:4], sys.argv[4], map_size=1 << 22)
with closing(LmdbDataReader(output, ["H", "O"])) as reader:
    assert len(reader) == 4
    assert reader.frame_nlocs.tolist() == [2, 2, 3, 3]
    assert reader.frame_system_ids.tolist() == [0, 0, 1, 1]
    assert reader.decode_batch([3, 0, 3])["atype"].tolist() == [
        [1, 0, 1], [1, 0, -1], [1, 0, 1]
    ]
"""
    for order in ("before", "after"):
        subprocess.run(
            [sys.executable, "-c", script, order, *sources, tmp_path / order],
            check=True,
        )


@pytest.mark.cpu_ci
def test_merge_unnamed_sources_preserves_type_identity(tmp_path: Path) -> None:
    def source(name: str, names: list[str], width: int = 2) -> str:
        frame = water_frame(width)
        frame["atom_names"] = names
        meta = {
            "nframes": 1,
            "frame_idx_fmt": "012d",
            "system_info": [{"natoms": [1] * width, "nframes": 1, "start_idx": 0}],
        }
        return write_lmdb(tmp_path / name, meta, [frame])

    first = source("first", ["O", "H"])
    other = source("other", ["O", "H"])
    dst = merge_lmdb([first, other], str(tmp_path / "target"), map_size=1 << 22)
    assert _metadata(dst)["system_info"] == {"natoms": [1, 1]}
    with closing(LmdbDataReader(dst, None)) as reader:
        assert reader.get_ntypes() == 2
        for i in range(2):
            np.testing.assert_array_equal(reader[i]["atype"], [0, 1])
            np.testing.assert_array_equal(reader[i]["real_natoms_vec"], [2, 2, 1, 1])
    with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
        original = dict(txn.cursor())
    for bad, reason in (
        (source("narrow", ["O"], width=1), "different widths"),
        (source("missing", ["O"]), "atom_names.*system_info"),
        (source("reversed", ["H", "O"]), "atom_names"),
    ):
        for order in ([first, bad], [bad, first]):
            with pytest.raises(ValueError, match=reason):
                merge_lmdb(order, dst, map_size=1 << 22)
            with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
                assert dict(txn.cursor()) == original


@pytest.mark.cpu_ci
def test_bad_label_index_preserves_destination(tmp_path: Path) -> None:
    src = _merge_source(tmp_path / "bad")
    with lmdb.open(src) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["label_availability"]["frame_ids"] = b""
        txn.put(b"__metadata__", msgpack.packb(meta))
    dst = _create_lmdb(str(tmp_path / "destination"), nframes=3)
    with pytest.raises(ValueError, match="frame_ids"):
        merge_lmdb([src], dst)
    assert _metadata(dst)["nframes"] == 3


@pytest.mark.cpu_ci
def test_merge_label_availability(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = _merge_source(tmp_path / "source")
    for legacy in (True, False):
        other = _merge_source(
            tmp_path / f"reverse-{legacy}", reverse=True, legacy=legacy
        )
        with caplog.at_level(logging.WARNING, logger="deepmd.data.lmdb.merge"):
            caplog.clear()
            dst = merge_lmdb([source, other], str(tmp_path / f"merge-{legacy}"))
        assert any(
            "Skipped 1/3 missing frame keys" in record.getMessage()
            and other in record.getMessage()
            and "'000000000000'" in record.getMessage()
            for record in caplog.records
        )
        index = _metadata(dst).get("label_availability")
        if legacy:
            assert index is None
        else:
            assert index["signatures"] == [["energy"], ["force"]]
            assert index["frame_ids"] == bytes([0, 1, 1, 0])
        with closing(LmdbDataReader(dst, ["H", "O"])) as reader:
            np.testing.assert_array_equal(reader.frame_nlocs, [6, 6, 3, 3])
            np.testing.assert_array_equal(reader.frame_system_ids, [0, 0, 1, 1])
            reader.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
            groups = reader.availability_groups(np.arange(4))
            expected = [[0, 1, 2, 3]] if legacy else [[0, 3], [1, 2]]
            assert [group.tolist() for group in groups] == expected
            batch = reader.decode_batch([0, 1, 2, 3])
            np.testing.assert_array_equal(batch["find_force"], [0, 1, 1, 0])
            np.testing.assert_array_equal(batch["atype"][0], [1, 1, 0, 0, 0, 0])
            np.testing.assert_array_equal(batch["atype"][2], [1, 0, 0, -1, -1, -1])
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            for i, (nloc, key) in enumerate(((6, 0), (6, 1), (3, 1), (3, 2))):
                frame = water_frame(nloc, key)
                del frame["forces" if i in (0, 3) else "energies"]
                assert txn.get(f"{i:012d}".encode()) == msgpack.packb(frame)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    "patch,reason",
    [
        ({"nframes": -1}, "Invalid LMDB frame count"),
        ({"nframes": True}, "Invalid LMDB frame count"),
        ({"nframes": "2"}, "Invalid LMDB frame count"),
        ({"frame_idx_fmt": ".0e"}, "LMDB frame key"),
        ({"frame_idx_fmt": "x"}, "LMDB frame key"),
        ({"frame_idx_fmt": "0<12d"}, "LMDB frame key"),
        ({"frame_idx_fmt": 12}, "LMDB frame key"),
        ({"frame_nlocs": [6]}, r"Expected 2 entries in LMDB frame_nlocs.*got 1"),
        ({"frame_nlocs": [6, 6, 6]}, r"Expected 2 entries in LMDB frame_nlocs.*got 3"),
        ({"frame_nlocs": [6.8, 6.1]}, "Expected integer entries in LMDB frame_nlocs"),
        ({"frame_nlocs": [6, True]}, "Expected integer entries in LMDB frame_nlocs"),
        ({"frame_nlocs": [0, 6]}, "LMDB frame_nlocs.*must lie in"),
        (
            {
                "frame_nlocs": {
                    "type": "<f8",
                    "shape": [2],
                    "data": np.array([6.0, 6.0], dtype=np.float64).tobytes(),
                }
            },
            "Expected integer entries in LMDB frame_nlocs",
        ),
        (
            {
                "frame_nlocs": {
                    "type": "<i4",
                    "shape": [2, 1],
                    "data": np.array([6, 6], dtype=np.int32).tobytes(),
                }
            },
            "Expected a 1-D array for LMDB frame_nlocs",
        ),
        ({"frame_system_ids": [0]}, r"Expected 2 entries in LMDB frame_system_ids"),
        ({"frame_system_ids": [-1, 0]}, "LMDB frame_system_ids.*must lie in"),
        (
            {"frame_system_ids": [0.5, 0.5]},
            "Expected integer entries in LMDB frame_system_ids",
        ),
        ({"type_map": ["O", ""]}, "Invalid LMDB type_map"),
        ({"type_map": []}, "Invalid LMDB type_map"),
        ({"type_map": ["O", "O"]}, "Invalid LMDB type_map"),
    ],
)
def test_invalid_source_metadata(tmp_path: Path, patch: dict, reason: str) -> None:
    """Every consumer reads the same structural index."""
    src = _create_lmdb(str(tmp_path / "src"), nframes=2)
    with lmdb.open(src) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
        meta.update(patch)
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
    with pytest.raises(ValueError, match=reason):
        LmdbIndex.read(src)
    assert not storage._is_lmdb_open(src)


@pytest.mark.cpu_ci
def test_untyped_frames_require_a_model_map(tmp_path: Path) -> None:
    meta = {"nframes": 1, "frame_idx_fmt": "012d"}
    src = write_lmdb(tmp_path / "source", meta, [water_frame(2)])
    with closing(LmdbDataReader(src, ["O", "H"])) as reader:
        np.testing.assert_array_equal(reader[0]["natoms"], [2, 2, 1, 1])
    for reader_type in (LmdbDataReader, LmdbTestData):
        with pytest.raises(ValueError, match=r"system_info\.natoms"):
            reader_type(src, None)
    with pytest.raises(ValueError, match=r"system_info\.natoms"):
        merge_lmdb([src], str(tmp_path / "merged"))


@pytest.mark.cpu_ci
def test_invalid_source_precedes_output_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = _create_lmdb(str(tmp_path / "good"), nframes=1)
    src = _create_lmdb(str(tmp_path / "src"), nframes=2)
    dst = _create_lmdb(str(tmp_path / "dst"), nframes=3)
    with lmdb.open(src) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["frame_nlocs"] = [1]
        txn.put(b"__metadata__", msgpack.packb(meta))
    with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
        original = dict(txn.cursor())
    for reader in (LmdbDataReader, LmdbTestData):
        with pytest.raises(ValueError, match="frame_nlocs"):
            reader(src, ["O", "H"])
        assert not storage._is_lmdb_open(src)
    monkeypatch.setattr(
        "deepmd.data.lmdb.merge.staged_lmdb",
        lambda *args: pytest.fail("unexpected staging"),
    )
    with pytest.raises(ValueError, match="frame_nlocs"):
        merge_lmdb([good, src], dst, map_size=1 << 22)
    with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
        assert dict(txn.cursor()) == original


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    "fault,reason",
    [
        ("coords", "frame 1.*second"),
        ("atom_types", "frame 1.*second"),
        ("count", "frame 1.*second"),
        ("alias", "Duplicate 'coord'"),
        ("energy", "Duplicate 'energy'"),
        ("forces", "frame 1.*second.*forces"),
        ("dtype", "frame 1.*second.*forces.*dtype name"),
        ("shape", "frame 1.*second.*forces.*shape"),
        ("origin", "frame 1.*second.*orig.*numeric array"),
        ("text", "frame 1.*second.*forces.*numeric array"),
        ("singular", "Singular LMDB cell"),
        ("axis", "Cartesian triples"),
        ("frame_mask", "frame_mask"),
        ("find_energy", "find_energy"),
        ("system", "frame_system_ids"),
        ("cells", "periodic and nonperiodic"),
        ("unknown", "mixed type_map"),
        ("order", "incompatible type_map"),
    ],
)
def test_invalid_second_source_preserves_destination(
    tmp_path: Path, fault: str, reason: str
) -> None:
    """A valid first source must not publish an unreadable or mislabelled merge."""
    first = _merge_source(tmp_path / "first")
    second = _merge_source(tmp_path / "second")
    dst = _create_lmdb(str(tmp_path / "output"), nframes=3)
    with lmdb.open(second) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["frame_nlocs"] = [6, 5 if fault == "count" else 6]
        meta["frame_system_ids"] = [0, 2**31 - 1 if fault == "system" else 1]
        if fault == "unknown":
            del meta["type_map"]
        elif fault == "order":
            meta["type_map"].reverse()
        else:
            key = b"000000000001"
            frame = msgpack.unpackb(txn.get(key))
            if fault == "alias":
                frame["coord"] = frame["coords"]
            elif fault == "energy":
                frame.update(energy=99.0, energies=4.0)
            elif fault == "forces":
                frame[fault]["data"] = frame[fault]["data"][:8]
            elif fault == "dtype":
                frame["forces"]["type"] = None
            elif fault == "shape":
                frame["forces"]["shape"] = [-1, 3]
            elif fault == "origin":
                frame["orig"] = {"type": "S1", "data": b"bad"}
            elif fault == "text":
                frame["forces"] = "corrupted"
            elif fault == "singular":
                frame["cells"]["data"] = np.diag([7.0, 7.0, 0.0]).tobytes()
            elif fault == "axis":
                frame["coords"]["shape"] = [3, 6]
            elif fault in ("frame_mask", "find_energy"):
                frame[fault] = [0, 1]
            else:
                frame.pop(fault, None)
            txn.put(key, msgpack.packb(frame))
        txn.put(b"__metadata__", msgpack.packb(meta))
    with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
        original = dict(txn.cursor())
    with pytest.raises(ValueError, match=reason):
        merge_lmdb([first, second], dst, map_size=1 << 22)
    with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
        assert dict(txn.cursor()) == original


@pytest.mark.cpu_ci
@pytest.mark.parametrize("mode", ["wrong_format", "all_deleted", "declared_empty"])
def test_merge_rejects_empty_or_unmatched_sources_without_damaging_destination(
    tmp_path: Path, mode: str
) -> None:
    """All-missing keys or empty merges abort before atomic publication."""
    src = _create_lmdb(str(tmp_path / "bad_src"), nframes=2)
    good = _create_lmdb(str(tmp_path / "good_src"), nframes=2)
    dst = _create_lmdb(str(tmp_path / "dst"), nframes=3)
    with lmdb.open(src) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
        if mode == "wrong_format":
            meta["frame_idx_fmt"] = "d"
        elif mode == "all_deleted":
            txn.delete(b"000000000000")
            txn.delete(b"000000000001")
        else:
            meta["nframes"] = 0
            txn.delete(b"000000000000")
            txn.delete(b"000000000001")
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))
    with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
        original = dict(txn.cursor())

    reason = (
        "empty merged LMDB" if mode == "declared_empty" else "no frame keys were found"
    )
    with pytest.raises(ValueError, match=reason):
        merge_lmdb([src], dst, map_size=1 << 22)
    with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
        assert dict(txn.cursor()) == original

    if mode != "declared_empty":
        # Pairing a valid source with a wholly unreadable source still aborts.
        with pytest.raises(ValueError, match="no frame keys were found"):
            merge_lmdb([good, src], dst, map_size=1 << 22)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert dict(txn.cursor()) == original

    if mode == "wrong_format":
        missing = r"LMDB frame 0 \(key '0'\) not found in '.*bad_src'"
        with closing(LmdbDataReader(src, ["O", "H"])) as reader:
            with pytest.raises(IndexError, match=missing):
                reader.decode_batch([0])
        with pytest.raises(IndexError, match=missing):
            next(LmdbTestData(src, ["O", "H"]).iter_test(chunk_atoms=6))


@pytest.mark.cpu_ci
def test_encoded_integer_tables_are_accepted(tmp_path: Path) -> None:
    """1-D encoded integer metadata tables remain supported across readers and merge."""
    src = _create_lmdb(str(tmp_path / "encoded"), nframes=2)
    with lmdb.open(src) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"), raw=False)
        meta["frame_nlocs"] = {
            "type": "<i8",
            "shape": [2],
            "data": np.array([6, 6], dtype=np.int64).tobytes(),
        }
        meta["frame_system_ids"] = {
            "type": "<u4",
            "shape": [2],
            "data": np.array([0, 1], dtype=np.uint32).tobytes(),
        }
        txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))

    with closing(LmdbDataReader(src, ["O", "H"], batch_size=2)) as reader:
        np.testing.assert_array_equal(reader.frame_nlocs, [6, 6])
        np.testing.assert_array_equal(reader.frame_system_ids, [0, 1])
    assert LmdbTestData(src, ["O", "H"]).get_test()["coord"].shape == (2, 18)
    dst = merge_lmdb([src], str(tmp_path / "merged"), map_size=1 << 22)
    meta = _metadata(dst)
    assert meta["frame_nlocs"] == [6, 6]
    assert meta["frame_system_ids"] == [0, 1]


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=(link.parent / target).is_dir())
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314 or isinstance(exc, PermissionError):
            pytest.skip(f"Symlink permission required: {exc}")
        raise


@pytest.fixture(scope="module")
def lmdb_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _create_lmdb(str(tmp_path_factory.mktemp("merge") / "source"), nframes=2)


class TestMergeDestination:
    @pytest.mark.cpu_ci
    def test_merge_preserves_linked_destination(
        self, tmp_path: Path, lmdb_dir: str
    ) -> None:
        target = tmp_path / "other"
        _create_lmdb(str(target), nframes=2)
        link = tmp_path / "linked"
        _symlink(link, target)
        with pytest.raises(ValueError, match="link"):
            merge_lmdb([lmdb_dir], str(link))
        assert link.is_symlink()
        with closing(LmdbDataReader(str(target), ["O", "H"])) as reader:
            assert len(reader) == 2

    @pytest.mark.cpu_ci
    def test_reject_file_before_copy(self, tmp_path: Path) -> None:
        dst = tmp_path / "output"
        dst.write_bytes(b"keep")
        # Malformed frame data would fail if copying began before the path check.
        source = _create_lmdb(str(tmp_path / "source"), nframes=1)
        with lmdb.open(source) as env, env.begin(write=True) as txn:
            txn.put(b"000000000000", b"")
        with pytest.raises(ValueError, match="non-directory"):
            merge_lmdb([source], str(dst))
        assert dst.read_bytes() == b"keep"

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize("failure", ["map_full", "readback", "publish"])
    def test_merge_retry_after_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        src = _create_lmdb(str(tmp_path / "source"), nframes=1, natoms=1024)
        dst = _create_lmdb(str(tmp_path / "destination"), nframes=2)

        def records() -> dict[bytes, bytes]:
            with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
                return dict(txn.cursor())

        original = records()
        if failure == "map_full":
            with pytest.raises(lmdb.MapFullError):
                merge_lmdb([src], dst, map_size=32768)
        elif failure == "readback":

            def wrong_width(metadata: dict) -> bytes:
                return msgpack.packb({**metadata, "frame_nlocs": [1]})

            with monkeypatch.context() as patch:
                patch.setattr("deepmd.data.lmdb.merge.pack_record", wrong_width)
                with pytest.raises(ValueError, match="frame_nlocs gives 1 slots"):
                    merge_lmdb([src], dst, map_size=8 << 20)
        else:
            rename = Path.rename

            def publish(path: Path, target: Path) -> Path:
                if path.name == "dataset.partial" and target == Path(dst):
                    assert not target.exists()
                    raise OSError("publish failed")
                return rename(path, target)

            with monkeypatch.context() as patch:
                patch.setattr(Path, "rename", publish)
                with pytest.raises(OSError, match="publish failed"):
                    merge_lmdb([src], dst, map_size=8 << 20)
        assert records() == original
        merge_lmdb([src], dst, map_size=8 << 20)
        with closing(LmdbDataReader(dst, ["O", "H"])) as reader:
            assert len(reader) == 1
            assert reader[0]["coord"].shape == (1024, 3)

    @pytest.mark.cpu_ci
    def test_failed_rollback_keeps_original(
        self, tmp_path: Path, lmdb_dir: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dst = _create_lmdb(str(tmp_path / "destination"), nframes=2)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            original = dict(txn.cursor())
        backup = []
        rename = Path.rename

        def fail_after_backup(path: Path, target: Path) -> Path:
            if path == Path(dst):
                backup.append(target)
                return rename(path, target)
            raise OSError("cannot restore" if path in backup else "cannot publish")

        monkeypatch.setattr(Path, "rename", fail_after_backup)
        with pytest.raises(OSError, match="cannot restore"):
            merge_lmdb([lmdb_dir], dst, map_size=8 << 20)
        with lmdb.open(str(backup[0]), readonly=True) as env, env.begin() as txn:
            assert dict(txn.cursor()) == original

    @pytest.mark.cpu_ci
    def test_lossy_frame_keys(self, tmp_path: Path, lmdb_dir: str) -> None:
        dst = str(tmp_path / "output")
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.put(
                b"__metadata__", msgpack.packb({"nframes": 12, "frame_idx_fmt": ".0e"})
            )
            for i in range(12):
                txn.put(format(i, ".0e").encode(), msgpack.packb(water_frame()))
            txn.put(b"notes", b"keep")
        with pytest.raises(ValueError, match="LMDB frame key"):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"notes") == b"keep"

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize(
        "relation", ["same", "ancestor", "descendant", "symlink", "file-link"]
    )
    def test_merge_rejects_overlapping_paths(
        self, tmp_path: Path, relation: str
    ) -> None:
        src = tmp_path / "input.lmdb"
        _create_lmdb(str(src), nframes=3, natoms=6)
        alias = tmp_path / "alias"
        if relation == "symlink":
            _symlink(alias, src)
        elif relation == "file-link":
            alias.mkdir()
            _symlink(alias / "data.mdb", src / "data.mdb")
        dst = {
            "same": src,
            "ancestor": tmp_path,
            "descendant": src / "out",
            "symlink": src,
            "file-link": src,
        }[relation]
        source = alias if alias.exists() else src
        with lmdb.open(str(src), readonly=True) as env, env.begin() as txn:
            original = dict(txn.cursor())
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(source)], str(dst))
        with lmdb.open(str(src), readonly=True) as env, env.begin() as txn:
            assert dict(txn.cursor()) == original
        with closing(LmdbDataReader(str(src), ["O", "H"])) as reader:
            assert len(reader) == 3

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize("chained", [False, True])
    def test_merge_preserves_source_alias_inside_destination(
        self, tmp_path: Path, chained: bool
    ) -> None:
        src = tmp_path / "input.lmdb"
        _create_lmdb(str(src), nframes=3, natoms=6)
        dst = tmp_path / "output.lmdb"
        dst.mkdir()
        sentinel = dst / "sentinel"
        sentinel.write_text("original")
        alias = dst / "source-link"
        _symlink(alias, src)
        source = alias
        if chained:
            source = tmp_path / "outer-link"
            _symlink(source, alias.relative_to(tmp_path))
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(source)], str(dst))
        assert alias.is_symlink()
        assert sentinel.read_text() == "original"
        with closing(LmdbDataReader(str(source), ["O", "H"])) as reader:
            assert len(reader) == 3

    @pytest.mark.cpu_ci
    @pytest.mark.skipif(os.name != "posix", reason="POSIX double-slash paths")
    @pytest.mark.parametrize("kind", ["descendant", "link", "chain"])
    def test_merge_preserves_double_slash_source(
        self, tmp_path: Path, kind: str
    ) -> None:
        dst = tmp_path / "output"
        dst.mkdir()
        (dst / "sentinel").touch()
        src = (dst if kind == "descendant" else tmp_path) / "input"
        _create_lmdb(str(src), nframes=3, natoms=6)
        source = "/" + str(src)
        if kind != "descendant":
            alias = dst / "link"
            _symlink(alias, src)
            source = "/" + str(alias)
            if kind == "chain":
                outer = tmp_path / "outer"
                _symlink(outer, source)
                source = str(outer)
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([source], str(dst))
        assert (dst / "sentinel").is_file()
        with closing(LmdbDataReader(source, ["O", "H"])) as reader:
            assert len(reader) == 3

    @pytest.mark.windows_ci
    @pytest.mark.skipif(os.name != "nt", reason="Windows directory junctions")
    def test_merge_preserves_junction_chain(self, tmp_path: Path) -> None:
        dst = tmp_path / "output"
        dst.mkdir()
        sentinel = dst / "sentinel"
        sentinel.touch()
        src = tmp_path / "input"
        _create_lmdb(str(src), nframes=3, natoms=6)
        outer = tmp_path / "outer"
        for link, target in [(dst / "inner", src), (outer, dst / "inner")]:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True
            )
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(outer)], str(dst))
        assert sentinel.is_file()
        with closing(LmdbDataReader(str(outer), ["O", "H"])) as reader:
            assert len(reader) == 3

    @pytest.mark.cpu_ci
    def test_empty_sources_preserve_destination(self, tmp_path: Path) -> None:
        dst = tmp_path / "output"
        _create_lmdb(str(dst))
        with pytest.raises(ValueError, match="source LMDB"):
            merge_lmdb([], str(dst))
        assert (dst / "data.mdb").is_file()

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize("existing", [False, True])
    def test_unrelated_directory_is_preserved(
        self, tmp_path: Path, lmdb_dir: str, existing: bool
    ) -> None:
        dst = tmp_path / "output"
        if existing:
            _create_lmdb(str(dst))
        else:
            dst.mkdir()
        marker = dst / "notes"
        marker.write_text("keep")
        with pytest.raises(ValueError, match="non-LMDB"):
            merge_lmdb([lmdb_dir], str(dst))
        assert marker.read_text() == "keep"

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize(
        "count,reason",
        [
            ("not-a-count", "Invalid LMDB frame count"),
            (-1, "Invalid LMDB frame count"),
            (True, "Invalid LMDB frame count"),
            (0, "LMDB contents"),
            (1, "LMDB contents"),
            (2, "LMDB contents"),
        ],
    )
    def test_malformed_destination_is_preserved(
        self, tmp_path: Path, lmdb_dir: str, count: int | str, reason: str
    ) -> None:
        dst = str(tmp_path / "output")
        if count == 2:
            _create_lmdb(dst, nframes=2)
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            if count == 2:
                txn.delete(b"000000000001")
            else:
                txn.put(b"__metadata__", msgpack.packb({"nframes": count}))
            if count != 0:
                txn.put(b"notes", b"keep")
            original = dict(txn.cursor())
        with pytest.raises(ValueError, match=reason):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert dict(txn.cursor()) == original

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize(
        "record",
        [
            {"coord": [1, 2, 3], "note": "point"},
            {"coords": water_frame()["coords"]},
            {"notes": "keep"},
            {"coord": None},
            {"coords": "keep"},
            {"coord": [1, 2]},
            {"coords": {"type": "<f8", "shape": [1, 3], "data": bytes(16)}},
        ],
    )
    def test_non_frame_before_valid_frame_is_preserved(
        self, tmp_path: Path, lmdb_dir: str, record: dict
    ) -> None:
        dst = str(tmp_path / "output")
        _create_lmdb(dst, nframes=2)
        payload = msgpack.packb(record)
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.put(b"000000000000", payload)
            original = dict(txn.cursor())
        with pytest.raises(ValueError, match="Invalid LMDB frame"):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert dict(txn.cursor()) == original

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize("nloc", [1.0, True])
    def test_destination_requires_integer_frame_sizes(
        self, tmp_path: Path, lmdb_dir: str, nloc: float | bool
    ) -> None:
        dst = _create_lmdb(str(tmp_path / "output"), nframes=1, natoms=1)
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            metadata = msgpack.unpackb(txn.get(b"__metadata__"))
            metadata["frame_nlocs"] = [nloc]
            txn.put(b"__metadata__", msgpack.packb(metadata))
            original = dict(txn.cursor())
        with pytest.raises(ValueError, match="integer entries in LMDB frame_nlocs"):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert dict(txn.cursor()) == original

    @pytest.mark.cpu_ci
    @pytest.mark.parametrize("alias", [False, True])
    def test_active_destination_is_preserved(
        self, tmp_path: Path, lmdb_dir: str, alias: bool
    ) -> None:
        dst = str(tmp_path / "output")
        _create_lmdb(dst, nframes=2)
        reader_path = Path(dst)
        if alias:
            reader_path = tmp_path / "reader"
            reader_path.mkdir()
            _symlink(reader_path / "data.mdb", Path(dst) / "data.mdb")
        with (
            closing(LmdbDataReader(str(reader_path), ["O", "H"])),
            pytest.raises(ValueError, match="open LMDB"),
        ):
            merge_lmdb([lmdb_dir], dst)
        assert _metadata(dst)["nframes"] == 2
