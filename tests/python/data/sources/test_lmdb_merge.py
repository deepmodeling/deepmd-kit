# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transactional LMDB merges, label reindexing and destination safety."""

import os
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
from deepmd.data.lmdb import (
    storage,
)
from deepmd.data.lmdb.merge import (
    merge_lmdb,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _make_frame,
)


def _merge_source(target: Path, *, reverse: bool = False, legacy: bool = False) -> str:
    """Reverse the signature table and leave a missing frame in the second input."""
    rows = [["energy"], ["force"]]
    ids = [0, 1]
    if reverse:
        rows.reverse()
        ids = [1, 0, 1]
    path = _create_lmdb(str(target), nframes=len(ids))
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for j, index in enumerate(ids):
            key = f"{j:012d}".encode()
            if reverse and j == 0:
                txn.delete(key)
                continue
            frame = _make_frame(seed=j)
            del frame["forces" if rows[index] == ["energy"] else "energies"]
            txn.put(key, msgpack.packb(frame))
        if not legacy:
            meta = msgpack.unpackb(txn.get(b"__metadata__"))
            meta["label_availability"] = {
                "version": 1,
                "signatures": rows,
                "frame_ids": bytes(ids),
            }
            txn.put(b"__metadata__", msgpack.packb(meta))
    return path


def test_bad_label_index_preserves_destination(tmp_path: Path) -> None:
    src = _merge_source(tmp_path / "bad")
    with lmdb.open(src) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["label_availability"]["frame_ids"] = b""
        txn.put(b"__metadata__", msgpack.packb(meta))
    dst = _create_lmdb(str(tmp_path / "destination"), nframes=3)
    with pytest.raises(ValueError, match="frame_ids"):
        merge_lmdb([src], dst)
    assert storage._read_metadata_of(dst)["nframes"] == 3


def test_merge_label_availability(tmp_path: Path) -> None:
    source = _merge_source(tmp_path / "source")
    for legacy in (True, False):
        other = _merge_source(
            tmp_path / f"reverse-{legacy}", reverse=True, legacy=legacy
        )
        dst = merge_lmdb([source, other], str(tmp_path / f"merge-{legacy}"))
        assert ("label_availability" in storage._read_metadata_of(dst)) == (not legacy)
        with closing(LmdbDataReader(dst, ["O", "H"])) as reader:
            reader.add_data_requirement([DataRequirementItem("force", 3, atomic=True)])
            groups = reader.availability_groups(np.arange(4))
            expected = [[0, 1, 2, 3]] if legacy else [[0, 3], [1, 2]]
            assert [group.tolist() for group in groups] == expected
            np.testing.assert_array_equal(
                reader.decode_batch([0, 1, 2, 3])["find_force"], [0, 1, 1, 0]
            )


def _link_directory(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314 or isinstance(exc, PermissionError):
            pytest.skip(f"Directory symlink permission required: {exc}")
        raise


@pytest.fixture(scope="module")
def lmdb_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _create_lmdb(str(tmp_path_factory.mktemp("merge") / "source"), nframes=2)


class TestMergeDestination:
    def test_merge_preserves_linked_destination(
        self, tmp_path: Path, lmdb_dir: str
    ) -> None:
        target = tmp_path / "other"
        _create_lmdb(str(target), nframes=2)
        link = tmp_path / "linked"
        _link_directory(link, target)
        with pytest.raises(ValueError, match="link"):
            merge_lmdb([lmdb_dir], str(link))
        assert link.is_symlink()
        with closing(LmdbDataReader(str(target), ["O", "H"])) as reader:
            assert len(reader) == 2

    def test_reject_file_before_copy(
        self, tmp_path: Path, lmdb_dir: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dst = tmp_path / "output"
        dst.write_bytes(b"keep")
        monkeypatch.setattr(
            "deepmd.data.lmdb.merge._copy_lmdb_source",
            lambda *args, **kwargs: pytest.fail("unexpected source copy"),
        )
        with pytest.raises(ValueError, match="non-directory"):
            merge_lmdb([lmdb_dir], str(dst))
        assert dst.read_bytes() == b"keep"

    @pytest.mark.parametrize("failure", ["map_full", "publish"])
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
        else:
            rename = Path.rename

            def publish(path: Path, target: Path) -> Path:
                if path.name == "merged" and target == Path(dst):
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

    def test_lossy_frame_keys(self, tmp_path: Path, lmdb_dir: str) -> None:
        dst = str(tmp_path / "output")
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.put(
                b"__metadata__", msgpack.packb({"nframes": 12, "frame_idx_fmt": ".0e"})
            )
            for i in range(12):
                txn.put(format(i, ".0e").encode(), msgpack.packb(_make_frame()))
            txn.put(b"notes", b"keep")
        with pytest.raises(ValueError, match="LMDB frame key"):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"notes") == b"keep"

    @pytest.mark.parametrize("relation", ["same", "ancestor", "descendant", "symlink"])
    def test_merge_rejects_overlapping_paths(
        self, tmp_path: Path, relation: str
    ) -> None:
        src = tmp_path / "input.lmdb"
        _create_lmdb(str(src), nframes=3, natoms=6)
        alias = tmp_path / "alias"
        if relation == "symlink":
            _link_directory(alias, src)
        dst = {
            "same": src,
            "ancestor": tmp_path,
            "descendant": src / "out",
            "symlink": alias,
        }[relation]
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(src)], str(dst))
        with closing(LmdbDataReader(str(src), ["O", "H"])) as reader:
            assert len(reader) == 3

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
        _link_directory(alias, src)
        source = alias
        if chained:
            source = tmp_path / "outer-link"
            _link_directory(source, alias.relative_to(tmp_path))
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([str(source)], str(dst))
        assert alias.is_symlink()
        assert sentinel.read_text() == "original"
        with closing(LmdbDataReader(str(source), ["O", "H"])) as reader:
            assert len(reader) == 3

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
            _link_directory(alias, src)
            source = "/" + str(alias)
            if kind == "chain":
                outer = tmp_path / "outer"
                _link_directory(outer, source)
                source = str(outer)
        with pytest.raises(ValueError, match="overlap"):
            merge_lmdb([source], str(dst))
        assert (dst / "sentinel").is_file()
        with closing(LmdbDataReader(source, ["O", "H"])) as reader:
            assert len(reader) == 3

    @pytest.mark.skipif(os.name != "nt", reason="Windows directory junctions")
    def test_merge_preserves_junction_chain(self, tmp_path: Path) -> None:
        import subprocess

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

    def test_empty_sources_preserve_destination(self, tmp_path: Path) -> None:
        dst = tmp_path / "output"
        _create_lmdb(str(dst))
        with pytest.raises(ValueError, match="source LMDB"):
            merge_lmdb([], str(dst))
        assert (dst / "data.mdb").is_file()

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

    @pytest.mark.parametrize("count", ["not-a-count", -1, True, 0, 1])
    def test_malformed_destination_is_preserved(
        self, tmp_path: Path, lmdb_dir: str, count: int | str
    ) -> None:
        dst = str(tmp_path / "output")
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.put(b"__metadata__", msgpack.packb({"nframes": count}))
            txn.put(b"notes", b"keep")
        with pytest.raises(ValueError, match="LMDB"):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"notes") == b"keep"

    def test_unrelated_key_cannot_replace_a_frame(
        self, tmp_path: Path, lmdb_dir: str
    ) -> None:
        dst = str(tmp_path / "output")
        _create_lmdb(dst, nframes=2)
        with lmdb.open(dst) as env, env.begin(write=True) as txn:
            txn.delete(b"000000000001")
            txn.put(b"notes", b"keep")
        with pytest.raises(ValueError, match="LMDB contents"):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"notes") == b"keep"

    @pytest.mark.parametrize(
        "record",
        [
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
        with pytest.raises(ValueError, match="Invalid LMDB frame"):
            merge_lmdb([lmdb_dir], dst)
        with lmdb.open(dst, readonly=True) as env, env.begin() as txn:
            assert txn.get(b"000000000000") == payload

    def test_active_destination_is_preserved(
        self, tmp_path: Path, lmdb_dir: str
    ) -> None:
        dst = str(tmp_path / "output")
        _create_lmdb(dst, nframes=2)
        with (
            closing(LmdbDataReader(dst, ["O", "H"])),
            pytest.raises(ValueError, match="open LMDB"),
        ):
            merge_lmdb([lmdb_dir], dst)
        assert storage._read_metadata_of(dst)["nframes"] == 2
