# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact LMDB restart state through the shared data system."""

import copy
import json
import shutil
from contextlib import (
    ExitStack,
    closing,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.group import (
    GroupedDataSystem,
    bind_batches,
)
from deepmd.data.lmdb import (
    prefetch,
    sampling,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.train.loss.ener import (
    EnergyLoss,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _create_lmdb_with_system_ids,
    _create_mixed_nloc_lmdb,
)


def _system(path, **kwargs):
    options = {"batch_size": 2, "seed": 7, "num_workers": 0, **kwargs}
    return LmdbDataSystem(path, ["O", "H"], **options)


def _draw(data, count):
    """Record frame identity and the consumed pass, not the prefetched pass."""
    return [
        (data.get_batch()["fid"], data.get_batch_pass_length()) for _ in range(count)
    ]


@pytest.fixture
def lmdb_path(tmp_path):
    return _create_lmdb(str(tmp_path / "progress.lmdb"), nframes=10)


@pytest.mark.parametrize(
    "workers,seed,consumed",
    [(0, None, 0), (2, None, 1), (2, 7, 4), (0, 7, 5), (2, None, 6)],
)
def test_logical_cursor_ignores_prefetch(lmdb_path, workers, seed, consumed):
    """Restart before, inside and across a pass, with real process prefetch."""
    options = {"num_workers": workers, "seed": seed}
    with closing(_system(lmdb_path, **options)) as original:
        _draw(original, consumed)
        saved = original.state_dict()
        assert saved["epoch"] == consumed // 5
        assert saved["batch_index"] == consumed % 5
        assert isinstance(saved["seed"], int)
        # Plain bounded metadata, not arrays, decoded data or permutations.
        assert len(json.dumps(saved)) < 2000
        # Reading statistics and changing the worker count must preserve the
        # same continuation, including an already queued training batch.
        next(original.iter_stat_batches(0))
        assert original.state_dict() == saved
        expected = _draw(original, 12)

        with closing(_system(lmdb_path, num_workers=2 - workers, seed=seed)) as resumed:
            resumed.load_state_dict(saved)
            assert resumed.state_dict() == saved
            assert _draw(resumed, 12) == expected
            parallel = original if workers else resumed
            assert parallel._batch_iterator.started


def test_stateful_transform_runs_only_on_consumed_frames(lmdb_path: str) -> None:
    visits = []

    def transform(frame: dict[str, Any], index: int) -> dict[str, Any]:
        visits.append(index)
        return frame

    with closing(_system(lmdb_path, num_workers=2)) as data:
        data.add_data_requirements([DataRequirementItem("energy", 1)])
        data.set_frame_transform(transform)
        first = data.get_batch()
        assert data.peek_batch() is None
        np.testing.assert_array_equal(visits, first["fid"])
        second = data.get_batch()
        np.testing.assert_array_equal(
            visits, np.concatenate([first["fid"], second["fid"]])
        )


def test_restore_is_lazy_until_trainer_configuration(tmp_path):
    """Reader/iterator construction predates label requirements and layout."""
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in (1, 4, 7):
            key = format(index, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            del frame["energies"]
            txn.put(key, msgpack.packb(frame, use_bin_type=True))
    requirements = [DataRequirementItem("energy", 1)]
    options = {"batch_size": "mix:24", "seed": 1}
    build_batches = sampling._build_all_batches
    with closing(_system(path, **options)) as original:
        original.add_data_requirements(requirements)
        original.use_ragged_batches(True)
        _draw(original, 3)
        saved = original.state_dict()
        expected = _draw(original, 15)

        with (
            patch.object(
                sampling, "_build_all_batches", side_effect=AssertionError("sampled")
            ),
            closing(_system(path, **options)) as resumed,
        ):
            with patch.object(
                resumed._reader, "decode_batch", side_effect=AssertionError("decoded")
            ):
                resumed.load_state_dict(saved)
                assert resumed.state_dict() == saved
            # Registration must still be legal, and not plan a sampler pass.
            resumed.add_data_requirements(requirements)
            resumed.use_ragged_batches(True)
            assert resumed._sampler._batches is None
            # End the build guard before actually asking for the next batch.
            with patch.object(sampling, "_build_all_batches", new=build_batches):
                assert _draw(resumed, 15) == expected


@pytest.mark.parametrize("workers,consumed", [(0, 5), (2, 4), (2, 6), (0, 9)])
def test_ragged_mixed_pass_lengths(tmp_path, workers, consumed):
    """A five-batch pass followed by a four-batch pass retains its boundary."""
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    options = {"batch_size": "mix:24", "seed": 1, "num_workers": workers}
    with closing(_system(path, **options)) as original:
        original.use_ragged_batches(True)
        history = _draw(original, consumed)
        assert history[0][1] == 5
        if consumed > 5:
            assert history[5][1] == 4
        saved = original.state_dict()
        expected = _draw(original, 15)
        with closing(_system(path, **options)) as resumed:
            resumed.load_state_dict(saved)
            resumed.use_ragged_batches(True)
            assert resumed.get_batch_pass_length() == expected[0][1]
            assert _draw(resumed, 15) == expected


@pytest.mark.parametrize("seed,consumed", [(None, 1), (7, 3), (7, 4)])
def test_equal_rank_cursors_reconstruct_each_shard(lmdb_path, seed, consumed):
    """Equal progress reconstructs each rank's partition of the same pass."""
    with ExitStack() as stack:
        originals = [
            stack.enter_context(
                closing(_system(lmdb_path, seed=seed, rank=rank, world_size=2))
            )
            for rank in range(2)
        ]
        for data in originals:
            _draw(data, consumed)
        saved = originals[0].state_dict()
        assert originals[1].state_dict() == saved
        for rank, original in enumerate(originals):
            expected = _draw(original, 10)
            resumed = stack.enter_context(
                closing(_system(lmdb_path, seed=seed, rank=rank, world_size=2))
            )
            resumed.load_state_dict(saved)
            assert _draw(resumed, 10) == expected


def test_restore_drops_existing_prefetch(lmdb_path):
    with closing(_system(lmdb_path, num_workers=2)) as data:
        _draw(data, 3)
        saved = data.state_dict()
        expected = _draw(data, 9)
        pool = data._batch_iterator._pool
        with (
            patch.object(sampling, "_build_all_batches") as build,
            patch.object(data._reader, "decode_batch") as decode,
            patch.object(prefetch, "_release_lmdb_executor") as release,
        ):
            data.load_state_dict(saved)
            build.assert_not_called()
            decode.assert_not_called()
            release.assert_not_called()
        assert data._batch_iterator._pool is pool
        assert _draw(data, 9) == expected


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("diagnostic_reads", [0, 1])
def test_same_pass_restore_reuses_sampling_plan(
    lmdb_path, world_size, diagnostic_reads
):
    """Display diagnostics must not rebuild a dataset-sized plan each time."""
    with closing(_system(lmdb_path, batch_size=1, world_size=world_size)) as data:
        _draw(data, 1)
        saved = data.state_dict()
        frame_counts = data._sampler.batch_frame_counts()
        with patch.object(
            sampling,
            "_build_all_batches",
            side_effect=AssertionError("rebuilt unchanged sampling plan"),
        ):
            _draw(data, diagnostic_reads)
            data.load_state_dict(saved)
            expected = _draw(data, 1)
            data.load_state_dict(saved)
            assert _draw(data, 1) == expected
            assert data._sampler.batch_frame_counts() is frame_counts


@pytest.mark.parametrize("world_size", [1, 2])
def test_cached_plan_before_layout_selection_is_invalidated(tmp_path, world_size):
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    options = {"batch_size": "mix:24", "seed": 1, "world_size": world_size}
    with closing(_system(path, **options)) as original:
        original.use_ragged_batches(True)
        _draw(original, 1)
        saved = original.state_dict()
        expected = _draw(original, 10)
        with closing(_system(path, **options)) as resumed:
            # An earlier metadata query is allowed to have cached the default
            # rectangular plan before the trainer selects the final layout.
            assert resumed.nbatches[0] > 0
            resumed.load_state_dict(saved)
            resumed.use_ragged_batches(True)
            assert _draw(resumed, 10) == expected


def test_unequal_rank_cursors_restore_independently(lmdb_path):
    """Local filtering may have consumed a different batch count per rank."""
    with ExitStack() as stack:
        saved = []
        for rank in range(2):
            original = stack.enter_context(
                closing(_system(lmdb_path, rank=rank, world_size=2))
            )
            _draw(original, rank + 1)
            saved.append(original.state_dict())
            expected = _draw(original, 10)
            resumed = stack.enter_context(
                closing(_system(lmdb_path, rank=rank, world_size=2))
            )
            resumed.load_state_dict(saved[-1])
            assert _draw(resumed, 10) == expected
        assert saved[0]["batch_index"] != saved[1]["batch_index"]


def test_projected_labels_follow_the_consumed_draw(tmp_path):
    """Logical sources and draws determine projections independently of storage."""
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i in range(10):
            key = format(i, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            types = frame["atom_types"]
            atype = np.frombuffer(types["data"], dtype=types["type"]).copy()
            atype[1] = -1
            types["data"] = atype.tobytes()
            d = 3 * (len(atype) - 1)
            h = np.arange(d * d, dtype=np.float32).reshape(d, d)
            # The matrix may include the stored phantom on both axes.
            if i % 2:
                keep = np.repeat(atype >= 0, 3)
                full = np.full((d + 3, d + 3), np.nan, dtype=np.float32)
                full[np.ix_(keep, keep)] = h
                h = full
            rows = np.arange(len(atype), dtype=np.float32)
            for field, values in (
                ("hessian", h),
                ("auxiliary", np.repeat(rows, 3)),
                ("atomic_energy", rows),
                ("atom_pref", rows),
            ):
                frame[field] = {"type": "<f4", "data": values.tobytes()}
            txn.put(key, msgpack.packb(frame, use_bin_type=True))

    with closing(_system(path, batch_size="mix:120")) as ordinary:
        ordinary.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        ordinary.use_ragged_batches(True)
        batch = ordinary.get_batch()
        assert (batch["atype"] >= 0).all() and "hessian" not in batch
        assert next(ordinary.iter_stat_batches(0))["find_atom_energy"]

    with closing(_system(path, batch_size="mix:120", num_workers=2)) as data:
        full = EnergyLoss(starter_learning_rate=1.0, start_pref_h=1.0)
        data.add_data_requirements(full.label_requirement)
        batch = data.get_batch()
        width = 3 * batch["atype"].shape[1]
        for types, flat in zip(batch["atype"], batch["hessian"], strict=True):
            keep = np.repeat(types >= 0, 3)
            d = int(keep.sum())
            expected = np.zeros((width, width))
            expected[np.ix_(keep, keep)] = np.arange(d * d).reshape(d, d)
            np.testing.assert_array_equal(flat.reshape(width, width), expected)

    loss = EnergyLoss(
        starter_learning_rate=1.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
        start_pref_pf=1.0,
        limit_pref_pf=1.0,
        hvp={"num_probes": 2},
    )

    def configure(dataset: Any, split: str) -> None:
        bind_batches(
            dataset,
            loss.label_requirement,
            ragged=split == "training",
            transform=loss.frame_transform(dataset.type_map, f"task/{split}"),
        )

    with closing(_system(path, batch_size="mix:120", num_workers=2)) as data:
        configure(data, "training")
        first = data.get_batch()
        assert "hessian" not in first and "auxiliary" not in first
        assert (first["atype"] >= 0).all()
        for counts in ("natoms", "real_natoms_vec"):
            np.testing.assert_array_equal(first[counts][:, 0], first["n_node"])
            np.testing.assert_array_equal(first[counts][:, 2:].sum(1), first["n_node"])
        offset = 0
        for n in first["n_node"]:
            nodes = slice(offset, offset + n)
            d = 3 * n
            z = first["hvp_probe"][nodes].reshape(d, 2)
            np.testing.assert_array_equal(np.abs(z), 1)
            expected = np.arange(d * d).reshape(d, d) @ z
            np.testing.assert_array_equal(first["hvp"][nodes].reshape(d, 2), expected)
            rows = np.delete(np.arange(n + 1), 1)
            np.testing.assert_array_equal(first["atom_energy"][nodes], rows)
            np.testing.assert_array_equal(
                first["atom_pref"].reshape(-1, 3)[nodes, 0], rows
            )
            offset += n
        saved = data.state_dict()
        pending = data.peek_batch()
        assert data.state_dict() == saved
        np.testing.assert_array_equal(data.get_batch()["hvp"], pending["hvp"])
        # The same frame appears once per pass, in a different shuffled row.
        row = pending["fid"].index(first["fid"][0])
        start = pending["n_node"][:row].sum()
        n = first["n_node"][0]
        assert not np.array_equal(
            first["hvp_probe"][:n], pending["hvp_probe"][start : start + n]
        )

    with closing(_system(path, batch_size="mix:120")) as resumed:
        resumed.load_state_dict(saved)
        configure(resumed, "training")
        stats = next(resumed.iter_stat_batches(0))
        assert stats["find_atom_energy"] and "atom_energy" in stats
        restored = resumed.get_batch()
        for name in ("hvp_probe", "hvp"):
            np.testing.assert_array_equal(restored[name], pending[name])

    # Copies keep the same projections, but never bypass the path check on
    # checkpoint loads. Two logical readers of the same file draw independently.
    replica = str(shutil.copytree(path, tmp_path / "other" / "renamed.lmdb"))
    readers = [_system(replica, batch_size="mix:120") for _ in range(2)]
    with closing(GroupedDataSystem(readers, [None, None], seed=7)) as group:
        with pytest.raises(ValueError, match="path changed"):
            readers[0].load_state_dict(saved)
        configure(group, "training")
        copied, independent = (reader.get_batch() for reader in readers)
        for name in ("fid", "hvp_probe", "hvp"):
            np.testing.assert_array_equal(first[name], copied[name])
        np.testing.assert_array_equal(copied["fid"], independent["fid"])
        assert not np.array_equal(copied["hvp_probe"], independent["hvp_probe"])

    with closing(_system(path, batch_size="mix:120")) as validation:
        configure(validation, "validation")
        fixed = validation.get_batch()
        padding = fixed["atype"] < 0
        assert padding.any()
        for name in ("hvp_probe", "hvp"):
            np.testing.assert_array_equal(fixed[name][padding], 0)
        repeated = validation.get_batch()
        np.testing.assert_array_equal(
            fixed["hvp"][np.argsort(fixed["fid"])],
            repeated["hvp"][np.argsort(repeated["fid"])],
        )

    with closing(_system(replica, batch_size=2, num_workers=2, seed=19)) as other:
        configure(other, "validation")
        by_id = {fid: row for row, fid in enumerate(fixed["fid"])}
        for _ in range(other.get_batch_pass_length()):
            batch = other.get_batch()
            rows = [by_id[fid] for fid in batch["fid"]]
            for name in ("hvp_probe", "hvp"):
                np.testing.assert_array_equal(
                    batch[name], fixed[name][rows, : batch[name].shape[1]]
                )


def test_auto_prob_targets_are_reproduced_and_validated(tmp_path):
    path = _create_lmdb_with_system_ids(str(tmp_path / "weighted.lmdb"), [4, 8])
    style = "prob_sys_size;0:1:0.7;1:2:0.3"
    with closing(_system(path, auto_prob_style=style)) as original:
        _draw(original, 4)
        saved = original.state_dict()
        expected = _draw(original, 12)
        with closing(_system(path, auto_prob_style=style)) as resumed:
            resumed.load_state_dict(saved)
            assert _draw(resumed, 12) == expected
        with closing(_system(path, auto_prob_style="prob_sys_size")) as changed:
            with pytest.raises(ValueError, match="block_targets"):
                changed.load_state_dict(saved)


@pytest.mark.parametrize(
    ("changed", "field"),
    [
        ({"batch_size": 3}, "batch_rule"),
        ({"seed": 12}, "configured_seed"),
        ({"world_size": 2}, "world_size"),
    ],
)
def test_sampling_configuration_mismatch(lmdb_path, changed, field):
    with closing(_system(lmdb_path)) as original:
        _draw(original, 2)
        saved = original.state_dict()
        with closing(_system(lmdb_path, **changed)) as resumed:
            with pytest.raises(ValueError, match=field):
                resumed.load_state_dict(saved)


@pytest.mark.parametrize("field", ["ragged", "availability_keys"])
def test_late_configuration_mismatch_is_checked_before_decode(tmp_path, field):
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    with closing(_system(path, batch_size="mix:24")) as original:
        if field == "ragged":
            original.use_ragged_batches(True)
        else:
            original.add_data_requirements([DataRequirementItem("energy", 1)])
        _draw(original, 2)
        saved = original.state_dict()
        with closing(_system(path, batch_size="mix:24")) as resumed:
            resumed.load_state_dict(saved)
            with (
                patch.object(resumed._reader, "decode_batch") as decode,
                pytest.raises(ValueError, match=field),
            ):
                resumed.get_batch()
            decode.assert_not_called()


@pytest.mark.parametrize(
    ("key", "value"),
    [("version", 99), ("epoch", -1), ("batch_index", 1.5), ("seed", None)],
)
def test_invalid_state_is_rejected(lmdb_path, key, value):
    with closing(_system(lmdb_path)) as data:
        saved = data.state_dict()
        invalid = copy.deepcopy(saved)
        invalid[key] = value
        with pytest.raises(ValueError):
            data.load_state_dict(invalid)
        assert data.state_dict() == saved


def test_out_of_range_cursor_is_checked_lazily(lmdb_path):
    with closing(_system(lmdb_path)) as data:
        saved = data.state_dict()
        saved["batch_index"] = 5
        data.load_state_dict(saved)
        with pytest.raises(ValueError, match="out of range"):
            data.get_batch()


def test_dataset_transaction_change_is_rejected(lmdb_path):
    with closing(_system(lmdb_path)) as original:
        saved = original.state_dict()
    with lmdb.open(lmdb_path) as env, env.begin(write=True) as txn:
        key = b"000000000000"
        frame = msgpack.unpackb(txn.get(key), raw=False)
        del frame["energies"]
        txn.put(key, msgpack.packb(frame, use_bin_type=True))
    with closing(_system(lmdb_path)) as resumed:
        with pytest.raises(ValueError, match="transaction"):
            resumed.load_state_dict(saved)


def test_different_dataset_is_rejected(lmdb_path, tmp_path):
    other = _create_lmdb(str(tmp_path / "other.lmdb"), nframes=10)
    with closing(_system(lmdb_path)) as original, closing(_system(other)) as resumed:
        with pytest.raises(ValueError, match="path"):
            resumed.load_state_dict(original.state_dict())
