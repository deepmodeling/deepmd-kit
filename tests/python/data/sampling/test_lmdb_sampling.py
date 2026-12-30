# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB frame selection, atom budgets and sampling probabilities."""

from contextlib import (
    closing,
)
from itertools import (
    pairwise,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data import random as dp_random
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.sampling import (
    DistributedLmdbBatchSampler,
    LmdbBatchSampler,
    _chop_mixed_nloc,
    compute_block_targets,
)
from deepmd.data.lmdb.validation import (
    LmdbTestData,
)

from ....cases.data.lmdb import (
    _create_lmdb_with_system_ids,
    _create_mixed_nloc_lmdb,
    _make_frame,
)


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _create_mixed_nloc_lmdb(str(tmp_path_factory.mktemp("groups") / "mixed"))


def _systems(path: Path, sizes: list[tuple[int, int]]) -> str:
    """Write systems specified by frame count and atoms per frame."""
    counts, widths = zip(*sizes, strict=True)
    nlocs = np.repeat(widths, counts)
    meta = {
        "nframes": len(nlocs),
        "frame_idx_fmt": "012d",
        "system_info": {"natoms": [widths[0] // 3, widths[0] - widths[0] // 3]},
        "frame_system_ids": np.repeat(np.arange(len(sizes)), counts).tolist(),
        "frame_nlocs": nlocs.tolist(),
        "type_map": ["O", "H"],
    }
    with lmdb.open(str(path)) as db, db.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(meta))
        for index, nloc in enumerate(nlocs.tolist()):
            frame = _make_frame(nloc, seed=index)
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))
    return str(path)


def test_batch_coverage_and_epoch_order(mixed: str) -> None:
    """Shuffling a pass preserves the reader's index and every input frame."""
    for rule in (2, "mix:36"):
        with closing(LmdbDataReader(mixed, ["O", "H"], batch_size=rule)) as reader:
            groups = {n: idx.copy() for n, idx in reader.nloc_groups.items()}
            sampler = LmdbBatchSampler(reader, shuffle=True, seed=5)
            replay = LmdbBatchSampler(reader, shuffle=True, seed=5)
            previous = None
            for _ in range(2):
                length = len(sampler)
                batches = list(sampler)
                assert len(batches) == length
                assert batches == list(replay)
                assert batches != previous
                assert sorted(i for batch in batches for i in batch) == list(range(10))
                for batch in batches:
                    nlocs = reader.frame_nlocs[batch]
                    if rule == 2:
                        assert len(batch) == 2
                        assert nlocs[0] == nlocs[1]
                    else:
                        assert len(batch) * max(nlocs) <= 36
                for nloc, indices in groups.items():
                    np.testing.assert_array_equal(reader.nloc_groups[nloc], indices)
                previous = batches


def test_sampler_cache_retains_no_per_frame_python_lists() -> None:
    """A cached pass exposes list batches without an epoch-sized GC traversal."""
    nframes = 10_000
    reader = SimpleNamespace(
        data_requirements_revision=0,
        mixed_nloc=False,
        nloc_groups={2: np.arange(nframes, dtype=np.int64)},
        frame_nlocs=np.full(nframes, 2, dtype=np.int32),
        frame_system_ids=None,
        availability_groups=lambda group: [group],
        get_batch_size_for_nloc=lambda _nloc: 100,
    )
    batches = LmdbBatchSampler(reader, shuffle=True, seed=42).batches()

    def retained_sequence_slots(value: object) -> int:
        if isinstance(value, (list, tuple)):
            return len(value) + sum(retained_sequence_slots(item) for item in value)
        if isinstance(value, dict):
            return sum(retained_sequence_slots(item) for item in value.values())
        if not isinstance(value, np.ndarray) and hasattr(value, "__dict__"):
            return retained_sequence_slots(vars(value))
        return 0

    assert retained_sequence_slots(batches) <= 2 * len(batches)
    yielded = list(batches)
    assert all(isinstance(batch, list) for batch in yielded)
    assert all(type(index) is int for batch in yielded for index in batch)
    assert sorted(index for batch in yielded for index in batch) == list(range(nframes))
    assert list(batches[::3]) == yielded[::3]


def test_mixed_packing(mixed: str) -> None:
    """Padded batches minimize step count. Ragged batches keep draw order."""
    order = list(reversed(range(10)))
    for budget in (18, 36, 72):
        rule = f"mix:{budget}"
        with closing(LmdbDataReader(mixed, ["O", "H"], batch_size=rule)) as reader:
            assert reader.mixed_nloc
            nlocs = reader.frame_nlocs
            batches = _chop_mixed_nloc(reader, order)
            np.testing.assert_array_equal(
                np.concatenate(batches), sorted(order, key=nlocs.__getitem__)
            )
            # The widest frame can take its nearest smaller neighbours at
            # no extra cost. Count steps from that end independently.
            steps = [0]
            for count, width in enumerate(sorted(nlocs), start=1):
                capacity = max(1, budget // width)
                steps.append(1 + steps[max(0, count - capacity)])
            assert len(batches) == steps[-1]
            for batch, following in pairwise(batches):
                assert (len(batch) + 1) * nlocs[following[0]] > budget
            assert all(len(b) * max(nlocs[b]) <= budget for b in batches)

            if budget == 36:
                reader.use_ragged_batches(True)
                flat = _chop_mixed_nloc(reader, order)
                np.testing.assert_array_equal(np.concatenate(flat), order)
                assert all(nlocs[b].sum() <= budget for b in flat)
                for batch, following in pairwise(flat):
                    assert nlocs[batch].sum() + nlocs[following[0]] > budget


def test_mix_tracks_the_atom_proportional_weighting(tmp_path: Path) -> None:
    """Mixing diminishes the excess weight of rare, underfilled size groups."""
    path = _systems(
        tmp_path / "skewed",
        [(120, 6), (80, 8), (60, 10), (3, 12), (2, 14), (2, 16), (1, 20)],
    )

    def weighting_error(spec: str) -> tuple[float, float, float]:
        with closing(LmdbDataReader(path, ["O", "H"], batch_size=spec)) as reader:
            nlocs = np.asarray(reader.frame_nlocs, dtype=np.float64)
            weight = np.empty(len(nlocs))
            slots = 0
            for batch in LmdbBatchSampler(reader, shuffle=True, seed=0):
                # A frame-averaged loss assigns 1 / batch size to each frame.
                weight[batch] = 1.0 / len(batch)
                slots += len(batch) * reader.batch_pad_nloc(batch)
            ratio = (weight / weight.mean()) / (nlocs / nlocs.mean())
            return np.std(np.log(ratio)), ratio.max(), nlocs.sum() / slots

    same_spread, same_worst, same_efficiency = weighting_error("max:120")
    mix_spread, mix_worst, mix_efficiency = weighting_error("mix:120")
    assert same_efficiency == 1.0
    assert mix_efficiency > 0.95
    assert mix_spread < 0.5 * same_spread
    assert mix_worst < 0.5 * same_worst


def test_mix_merges_small_neighbouring_atom_count_groups(tmp_path: Path) -> None:
    path = _systems(tmp_path / "graded", [(2, 6), (2, 7), (2, 8)])
    for spec, expected in (("max:72", [12, 14, 16]), ("mix:72", [48])):
        with closing(LmdbDataReader(path, ["O", "H"], batch_size=spec)) as reader:
            costs = [
                len(b) * reader.batch_pad_nloc(b)
                for b in LmdbBatchSampler(reader, shuffle=False)
            ]
            assert costs == expected


def test_mix_distributed_partition_is_disjoint_and_complete(mixed: str) -> None:
    with closing(LmdbDataReader(mixed, ["O", "H"], batch_size="mix:24")) as reader:
        indices = []
        for rank in range(2):
            sampler = DistributedLmdbBatchSampler(
                reader, rank=rank, world_size=2, shuffle=True, seed=4
            )
            batches = list(sampler)
            assert len(sampler) == len(batches)
            indices.extend(i for batch in batches for i in batch)
        assert sorted(indices) == list(range(len(reader)))


def test_batch_size_rules(mixed: str) -> None:
    """Auto rounds up, max rounds down and an oversized frame still fits."""
    for rule, expected in (("auto:32", [6, 4, 3, 1]), ("max:32", [5, 3, 2, 1])):
        with closing(LmdbDataReader(mixed, ["O", "H"], batch_size=rule)) as reader:
            sizes = [reader.get_batch_size_for_nloc(n) for n in (6, 9, 12, 33)]
            assert sizes == expected
    for spec in ("filter:", "filter:0", "max:-1"):
        with pytest.raises(ValueError, match="positive"):
            LmdbDataReader(mixed, ["O", "H"], batch_size=spec)


def test_filter_drops_large_nloc_groups(mixed: str) -> None:
    """An inclusive threshold keeps whole size groups without system metadata."""
    for limit, sizes, count in ((6, {6}, 4), (10, {6, 9}, 8), (100, {6, 9, 12}, 10)):
        with closing(LmdbDataReader(mixed, ["O", "H"], f"filter:{limit}")) as reader:
            assert set(reader.nloc_groups) == sizes
            assert len(reader) == count
            assert reader.get_batch_size_for_nloc(6) == max(1, limit // 6)
            assert reader.nsystems == 1
            assert reader.frame_system_ids is None
            batches = list(LmdbBatchSampler(reader, shuffle=False))
            assert sorted(i for batch in batches for i in batch) == list(range(count))
            assert all(len(set(reader.frame_nlocs[b])) == 1 for b in batches)


def test_filter_preserves_frame_and_system_ids(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Filtering a middle and trailing system leaves holes in source keys only."""
    path = _systems(tmp_path / "systems", [(2, 6), (1, 20), (6, 9), (2, 20)])
    with closing(LmdbDataReader(path, ["O", "H"], "filter:10")) as reader:
        keys = [0, 1, 3, 4, 5, 6, 7, 8]
        assert len(reader) == len(keys)
        assert [reader[i]["fid"] for i in range(len(reader))] == keys
        assert reader.decode_batch([2, 0])["fid"] == [3, 0]
        np.testing.assert_array_equal(reader.frame_nlocs, [6] * 2 + [9] * 6)
        assert reader.nsystems == 4
        assert reader.system_nframes == [2, 0, 6, 0]
        assert not len(reader.system_groups.get(3, []))
        for i in (-1, len(reader)):
            with pytest.raises(IndexError):
                reader[i]

        with caplog.at_level("INFO", logger="deepmd.data.lmdb.sampling"):
            assert (
                compute_block_targets(
                    "prob_sys_size;0:3:0.8;3:4:0.2", 4, reader.system_nframes
                )
                == []
            )
        assert "empty blocks" in caplog.text
        targets = compute_block_targets(
            "prob_sys_size;0:1:0.5;1:4:0.5", 4, reader.system_nframes
        )
        assert targets == [([0], 6), ([1, 2, 3], 6)]
        sampler = LmdbBatchSampler(reader, seed=0, block_targets=targets)
        batches = list(sampler)
        assert all(len(set(reader.frame_nlocs[b])) == 1 for b in batches)
        indices = np.concatenate(batches)
        np.testing.assert_array_equal(np.bincount(indices), [3, 3, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(
            np.bincount(reader.frame_system_ids[indices], minlength=4), [6, 0, 6, 0]
        )


def test_stored_index_uses_original_frame_positions(tmp_path: Path) -> None:
    """A stored label index stays aligned through filtering and subsampling."""
    path = _systems(tmp_path / "indexed", [(2, 6), (2, 12), (2, 6)])
    ids = bytes([0, 1, 0, 0, 1, 0])
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["label_availability"] = {
            "version": 1,
            "signatures": [[], ["force"]],
            "frame_ids": ids,
        }
        txn.put(b"__metadata__", msgpack.packb(meta))
        for index, present in enumerate(ids):
            if not present:
                key = f"{index:012d}".encode()
                frame = msgpack.unpackb(txn.get(key))
                del frame["forces"]
                txn.put(key, msgpack.packb(frame))
    req = [DataRequirementItem("force", 3, atomic=True)]
    with closing(LmdbDataReader(path, ["O", "H"], "filter:10")) as train:
        train.add_data_requirement(req)
        groups = train.availability_groups(np.arange(4))
        assert [group.tolist() for group in groups] == [[0, 3], [1, 2]]
        np.testing.assert_array_equal(
            train.decode_batch([3, 2, 1, 0])["find_force"], [0, 1, 1, 0]
        )
    state = dp_random.get_state()
    try:
        dp_random.seed(124)
        test = LmdbTestData(path, ["O", "H"], shuffle_test=True, max_frames=3)
    finally:
        dp_random.set_state(state)
    test.add_data_requirement(req)
    assert sum(map(len, test.nloc_groups.values())) == 5
    for indices in test.nloc_groups.values():
        groups = test.availability_groups(indices)
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.sort(indices))
        for group in groups:
            assert len({ids[i] for i in group}) == 1


def test_uniform_targets_balance_retained_systems() -> None:
    assert compute_block_targets("prob_uniform", 3, [1, 0, 9]) == [([0], 5), ([2], 5)]
    assert compute_block_targets("prob_uniform", 2, [9, 9]) == []
    assert compute_block_targets("prob_uniform", 2, [0, 0]) == []
    counts = [100000] + [1] * 999
    targets = compute_block_targets("prob_uniform", len(counts), counts)
    assert len(targets) == len(counts)
    assert {target for _, target in targets} == {101}
    total = sum(target for _, target in targets)
    assert sum(counts) <= total < sum(counts) + len(counts)


def test_uniform_sampler_balances_a_bounded_pass(tmp_path: Path) -> None:
    """Uniform sampling revisits large systems across reproducible passes."""
    path = _create_lmdb_with_system_ids(str(tmp_path / "uniform"), [7, 10, 13])
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=7)) as reader:
        assert reader.nsystems == 3
        assert reader.system_nframes == [7, 10, 13]
        assert [len(reader.system_groups[i]) for i in range(3)] == [7, 10, 13]
        targets = compute_block_targets(
            "prob_uniform", reader.nsystems, reader.system_nframes
        )
        sampler = LmdbBatchSampler(reader, seed=42, block_targets=targets)
        seen = set()
        for epoch in range(16):
            sampler.set_epoch(epoch)
            expected_batches = len(sampler)
            batches = list(sampler)
            assert len(batches) == expected_batches
            indices = np.concatenate(batches)
            np.testing.assert_array_equal(
                np.bincount(reader.frame_system_ids[indices]), [10, 10, 10]
            )
            counts = np.bincount(indices, minlength=len(reader))
            np.testing.assert_array_equal(sorted(counts[:7]), [1] * 4 + [2] * 3)
            np.testing.assert_array_equal(counts[7:17], 1)
            assert counts[17:].max() == 1
            seen.update(indices.tolist())
            sampler.set_epoch(epoch)
            assert list(sampler) == batches
        assert seen == set(range(len(reader)))


def test_block_sampling_preserves_unassigned_frames(tmp_path: Path) -> None:
    """A non-integral expansion draws distinct remainders from each epoch."""
    path = _create_lmdb_with_system_ids(str(tmp_path / "weighted"), [10, 23, 13])
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=4)) as reader:
        counts = reader.system_nframes
        style = "prob_sys_size;0:2:0.5;2:3:0.5"
        assert compute_block_targets(style, 3, [5, 8, 13]) == []
        assert compute_block_targets(style, 3, counts) == [
            ([0, 1], 33),
            ([2], 33),
        ]
        targets = compute_block_targets("prob_sys_size;0:1:0.5;1:2:0.5", 3, counts)
        assert targets == [([0], 23), ([1], 23)]
        sampler = LmdbBatchSampler(reader, seed=42, block_targets=targets)
        draws = set()
        for _ in range(5):
            multiplicity = np.bincount(np.concatenate(list(sampler)))
            assert sorted(multiplicity[:10]) == [2] * 7 + [3] * 3
            np.testing.assert_array_equal(multiplicity[10:], np.ones(36))
            draws.add(tuple(multiplicity[:10]))
        assert len(draws) > 1


def test_sampler_allocates_block_target_across_find_signatures(tmp_path: Path) -> None:
    """The two label groups of one system share a single integer quota."""
    path = _create_lmdb_with_system_ids(str(tmp_path / "split"), [2])
    with lmdb.open(path) as db, db.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["label_availability"] = {
            "version": 1,
            "signatures": [["force"], []],
            "frame_ids": bytes([0, 1]),
        }
        txn.put(b"__metadata__", msgpack.packb(meta))
        frame = msgpack.unpackb(txn.get(b"000000000001"))
        del frame["forces"]
        txn.put(b"000000000001", msgpack.packb(frame))
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=3)) as reader:
        reader.add_data_requirement([DataRequirementItem("force", 3, atomic=True)])
        sampler = LmdbBatchSampler(reader, shuffle=False, block_targets=[([0], 3)])
        batches = list(sampler)
        assert len(sampler) == len(batches) == 2
        assert sorted(map(len, batches)) == [1, 2]
        assert all(len(set(batch)) == 1 for batch in batches)
        assert sorted(np.bincount(np.concatenate(batches))) == [1, 2]

        sampler = LmdbBatchSampler(
            reader, shuffle=False, seed=42, block_targets=[([0], 1)]
        )
        seen = set()
        for _ in range(16):
            (batch,) = sampler
            assert len(batch) == 1
            seen.update(batch)
        assert seen == {0, 1}
