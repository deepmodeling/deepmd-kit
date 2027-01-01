# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest
from contextlib import (
    closing,
)
from itertools import (
    pairwise,
)
from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.lmdb.batch import (
    LmdbTestData,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.train.sampling.lmdb.plan import (
    DistributedLmdbBatchSampler,
    LmdbBatchSampler,
    LmdbDataReader,
    _chop_mixed_nloc,
    compute_block_targets,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
)
from tests.cases.sources.lmdb import (
    _create_lmdb,
    _create_lmdb_with_system_ids,
    training_array,
    training_frame,
    write_mixed_lmdb,
)


def _index_force_availability(path: str, available: list[bool]) -> None:
    """Order signatures by first occurrence and omit missing frame payloads."""
    states = list(dict.fromkeys(available))
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["label_availability"] = {
            "version": 1,
            "signatures": [["force"] if present else [] for present in states],
            "frame_ids": bytes(states.index(present) for present in available),
        }
        txn.put(b"__metadata__", msgpack.packb(meta))
        for index, present in enumerate(available):
            if not present:
                key = f"{index:012d}".encode()
                frame = msgpack.unpackb(txn.get(key))
                del frame["forces"]
                txn.put(key, msgpack.packb(frame))


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_lmdb_batch_size_requires_a_frame_count(mixed_nloc_lmdb: str) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        LmdbDataSystem(mixed_nloc_lmdb, None, batch_size=True, num_workers=0)
    with closing(
        LmdbDataSystem(mixed_nloc_lmdb, None, batch_size=1, num_workers=0)
    ) as data:
        assert len(data.get_batch()["fid"]) == 1


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_batch_coverage_and_epoch_order(mixed_nloc_lmdb: str) -> None:
    """Shuffling a pass preserves the reader's index and every input frame."""
    for rule in (2, "mix:36"):
        with closing(
            LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], batch_size=rule)
        ) as reader:
            groups = {n: idx.copy() for n, idx in reader.nloc_groups.items()}
            sampler = LmdbBatchSampler(reader, shuffle=True, seed=5)
            replay = LmdbBatchSampler(reader, shuffle=True, seed=5)
            previous = None
            plan = sampler.batches()
            assert list(plan[::3]) == list(plan)[::3]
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


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_mixed_packing(mixed_nloc_lmdb: str) -> None:
    """Padded batches minimize step count. Ragged batches keep draw order."""
    order = list(reversed(range(10)))
    for budget in (18, 36, 72):
        rule = f"mix:{budget}"
        with closing(
            LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], batch_size=rule)
        ) as reader:
            assert reader.mixed_nloc
            nlocs = reader.frame_nlocs
            indices, stops = _chop_mixed_nloc(reader, order)
            batches = np.split(indices, stops[:-1])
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
                indices, stops = _chop_mixed_nloc(reader, order)
                flat = np.split(indices, stops[:-1])
                np.testing.assert_array_equal(np.concatenate(flat), order)
                assert all(nlocs[b].sum() <= budget for b in flat)
                for batch, following in pairwise(flat):
                    assert nlocs[batch].sum() + nlocs[following[0]] > budget


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_mix_tracks_the_atom_proportional_weighting(tmp_path: Path) -> None:
    """Mixing diminishes the excess weight of rare, underfilled size groups."""
    path = _create_lmdb_with_system_ids(
        str(tmp_path / "skewed"),
        [120, 80, 60, 3, 2, 2, 1],
        natoms=[6, 8, 10, 12, 14, 16, 20],
        type_map=["O", "H"],
    )

    def weighting_error(spec: str) -> tuple[float, float, float]:
        with closing(LmdbDataReader(path, ["O", "H"], batch_size=spec)) as reader:
            nlocs = np.asarray(reader.frame_nlocs, dtype=np.float64)
            batches = list(LmdbBatchSampler(reader, shuffle=True, seed=0))
            np.testing.assert_array_equal(
                np.sort(np.concatenate(batches)), np.arange(len(nlocs))
            )
            weight = np.empty(len(nlocs))
            slots = 0
            for batch in batches:
                # A frame-averaged loss assigns 1 / batch size to each frame.
                weight[batch] = 1.0 / len(batch)
                slots += len(batch) * max(nlocs[batch])
            ratio = (weight / weight.mean()) / (nlocs / nlocs.mean())
            return np.std(np.log(ratio)), ratio.max(), nlocs.sum() / slots

    same_spread, same_worst, same_efficiency = weighting_error("max:120")
    mix_spread, mix_worst, mix_efficiency = weighting_error("mix:120")
    assert same_efficiency == 1.0
    assert mix_efficiency > 0.95
    assert mix_spread < 0.5 * same_spread
    assert mix_worst < 0.5 * same_worst


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_divisible_mix_partition_is_disjoint_and_complete(mixed_nloc_lmdb: str) -> None:
    """No rank needs padding when the number of batches is divisible by two."""
    with closing(
        LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], batch_size="mix:24")
    ) as reader:
        indices = []
        for rank in range(2):
            sampler = DistributedLmdbBatchSampler(
                reader, rank=rank, world_size=2, shuffle=True, seed=4
            )
            batches = list(sampler)
            assert len(sampler) == len(batches)
            indices.extend(i for batch in batches for i in batch)
        assert sorted(indices) == list(range(len(reader)))


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_batch_size_rules(mixed_nloc_lmdb: str) -> None:
    """Auto rounds up, max rounds down and an oversized frame still fits."""
    for rule, expected in (("auto:32", [6, 4, 3, 1]), ("max:32", [5, 3, 2, 1])):
        with closing(
            LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], batch_size=rule)
        ) as reader:
            sizes = [reader.get_batch_size_for_nloc(n) for n in (6, 9, 12, 33)]
            assert sizes == expected
    for spec in ("filter:", "filter:0", "max:-1"):
        with pytest.raises(ValueError, match="positive"):
            LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], batch_size=spec)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_filter_drops_large_nloc_groups(mixed_nloc_lmdb: str) -> None:
    """An inclusive threshold keeps whole size groups without system metadata."""
    for limit, sizes, count in ((6, {6}, 4), (10, {6, 9}, 8), (100, {6, 9, 12}, 10)):
        with closing(
            LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], f"filter:{limit}")
        ) as reader:
            assert set(reader.nloc_groups) == sizes
            assert len(reader) == count
            assert reader.get_batch_size_for_nloc(6) == max(1, limit // 6)
            assert reader.nsystems == 1
            assert reader.frame_system_ids is None
            batches = list(LmdbBatchSampler(reader, shuffle=False))
            assert sorted(i for batch in batches for i in batch) == list(range(count))
            assert all(len(set(reader.frame_nlocs[b])) == 1 for b in batches)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_filter_preserves_frame_and_system_ids(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Filtering a middle and trailing system leaves holes in source keys only."""
    path = _create_lmdb_with_system_ids(
        str(tmp_path / "systems"),
        [2, 1, 6, 2],
        natoms=[6, 20, 9, 20],
        type_map=["O", "H"],
    )
    with closing(LmdbDataReader(path, ["O", "H"], "filter:10")) as reader:
        keys = [0, 1, 3, 4, 5, 6, 7, 8]
        assert len(reader) == len(keys)
        assert [reader[i]["fid"] for i in range(len(reader))] == keys
        assert reader.decode_batch([2, 0])["fid"] == [3, 0]
        np.testing.assert_array_equal(reader.frame_nlocs, [6] * 2 + [9] * 6)
        assert reader.nsystems == 4
        np.testing.assert_array_equal(reader.sampling_systems, [0, 2])
        assert reader.system_nframes == [2, 6]
        assert 3 not in reader.frame_system_ids
        for i in (-1, len(reader)):
            with pytest.raises(IndexError):
                reader[i]

        with caplog.at_level("INFO", logger="deepmd.train.sampling.plan.probabilities"):
            assert (
                compute_block_targets(
                    "prob_sys_size;0:3:0.8;3:4:0.2",
                    4,
                    reader.system_nframes,
                    system_ids=reader.sampling_systems,
                )
                == []
            )
        assert "empty blocks" in caplog.text
        targets = compute_block_targets(
            "prob_sys_size;0:1:0.5;1:4:0.5",
            4,
            reader.system_nframes,
            system_ids=reader.sampling_systems,
        )
        assert targets == [([0], 6), ([2], 6)]
        sampler = LmdbBatchSampler(reader, seed=0, block_targets=targets)
        batches = list(sampler)
        assert all(len(set(reader.frame_nlocs[b])) == 1 for b in batches)
        indices = np.concatenate(batches)
        np.testing.assert_array_equal(np.bincount(indices), [3, 3, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(
            np.bincount(reader.frame_system_ids[indices], minlength=4), [6, 0, 6, 0]
        )


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_stored_index_uses_original_frame_positions(tmp_path: Path) -> None:
    """A stored label index stays aligned through filtering and sequential reads."""
    path = _create_lmdb_with_system_ids(
        str(tmp_path / "indexed"), [2, 2, 2], natoms=[6, 12, 6], type_map=["O", "H"]
    )
    available = [False, True, False, False, True, False]
    _index_force_availability(path, available)
    req = [DataRequirementItem("force", 3, atomic=True)]
    with closing(LmdbDataReader(path, ["O", "H"], "filter:10")) as train:
        train.add_data_requirements(req)
        groups = train.availability_groups(np.arange(4))
        assert [group.tolist() for group in groups] == [[0, 3], [1, 2]]
        np.testing.assert_array_equal(
            train.decode_batch([3, 2, 1, 0])["find_force"], [0, 1, 1, 0]
        )
    test = LmdbTestData(path, ["O", "H"])
    test.add_data_requirements(req)
    flags = [
        bool(chunk["find_force"])
        for chunk in test.iter_test(chunk_atoms=100)
        for _ in range(len(chunk["type"]))
    ]
    assert flags == available


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("uniform", [True, False])
def test_sparse_systems_match_dense_sampling(tmp_path: Path, uniform: bool) -> None:
    """A gap changes range endpoints without changing quotas or frame order."""
    dense = _create_lmdb_with_system_ids(str(tmp_path / "dense"), [2, 5])
    sparse = _create_lmdb_with_system_ids(str(tmp_path / "sparse"), [2, 5])
    last = 65535
    with lmdb.open(sparse) as env, env.begin(write=True) as txn:
        meta = msgpack.unpackb(txn.get(b"__metadata__"))
        meta["frame_system_ids"] = [0, 0] + [last] * 5
        txn.put(b"__metadata__", msgpack.packb(meta))

    with closing(LmdbDataReader(sparse, None)) as reader:
        assert reader.system_nframes == [2, 5]
        np.testing.assert_array_equal(reader.sampling_systems, [0, last])

    def system(path: str, end: int) -> LmdbDataSystem:
        style = "prob_uniform" if uniform else f"prob_sys_size;0:1:0.5;1:{end}:0.5"
        return LmdbDataSystem(
            path, None, batch_size=2, auto_prob_style=style, seed=27, num_workers=0
        )

    with (
        closing(system(dense, 2)) as reference,
        closing(system(sparse, last + 1)) as data,
    ):
        for _ in range(3):
            size = reference.get_batch_pass_length(planned=True)
            expected = [reference.get_batch()["fid"] for _ in range(size)]
            actual = [data.get_batch()["fid"] for _ in range(size)]
            assert actual == expected
            counts = np.bincount(np.concatenate(actual) >= 2)
            np.testing.assert_array_equal(counts, [4, 4] if uniform else [5, 5])


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_block_targets_keep_exact_decimal_quotas() -> None:
    assert compute_block_targets("prob_sys_size;0:1:0.57;1:2:0.43", 2, [57, 1]) == [
        ([0], 57),
        ([1], 43),
    ]


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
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


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_uniform_sampler_balances_a_bounded_pass(tmp_path: Path) -> None:
    """Uniform sampling revisits large systems across reproducible passes."""
    path = _create_lmdb_with_system_ids(str(tmp_path / "uniform"), [7, 10, 13])
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=7)) as reader:
        assert reader.nsystems == 3
        assert reader.system_nframes == [7, 10, 13]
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


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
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


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("split_labels", [True, False])
def test_block_expansion_across_groups_and_restart(
    tmp_path: Path, split_labels: bool
) -> None:
    """The extra draw can land in either group and replays from a mid-pass cursor."""
    path = _create_lmdb_with_system_ids(
        str(tmp_path / "groups"), [1, 1, 3], natoms=[6, 6 if split_labels else 9, 12]
    )
    if split_labels:
        _index_force_availability(path, [True, False, True, True, True])

    def system() -> LmdbDataSystem:
        data = LmdbDataSystem(
            path,
            None,
            batch_size=1,
            seed=20,
            auto_prob_style="prob_sys_size;0:2:0.5;2:3:0.5",
            num_workers=0,
        )
        data.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        return data

    with closing(system()) as data, closing(system()) as replay:
        draws = [data.get_batch()["fid"][0] for _ in range(2)]
        replay.load_state_dict(data.state_dict())
        repeated = set()
        for _ in range(10):
            while len(draws) < 6:
                actual = data.get_batch()["fid"]
                assert actual == replay.get_batch()["fid"]
                draws.extend(actual)
            counts = np.bincount(draws, minlength=5)
            np.testing.assert_array_equal(sorted(counts[:2]), [1, 2])
            np.testing.assert_array_equal(counts[2:], 1)
            repeated.add(int(counts.argmax()))
            draws.clear()
        assert repeated == {0, 1}


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_sampler_allocates_block_target_across_find_signatures(tmp_path: Path) -> None:
    """The two label groups of one system share a single integer quota."""
    path = _create_lmdb_with_system_ids(str(tmp_path / "split"), [2])
    _index_force_availability(path, [True, False])
    with closing(LmdbDataReader(path, ["O", "H"], batch_size=3)) as reader:
        reader.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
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


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
class TestLmdbTrainingData(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        self.lmdb_path = os.path.join(self.tmpdir, "test.lmdb")

    def test_validation_and_neighbor_stats_use_filtered_keys(self) -> None:
        """Discarded frames have a different boundary condition and no Hessian."""
        path = os.path.join(self.tmpdir, "filtered.lmdb")
        nlocs = [4, 3, 4, 3, 4, 3]
        frames = [training_frame(nloc, i) for i, nloc in enumerate(nlocs)]
        for index, frame in enumerate(frames):
            if nlocs[index] == 3:
                frame["hessian"] = training_array(np.eye(9) * index)
            else:
                del frame["cells"]
        write_mixed_lmdb(path, nlocs, frames)
        selection = DataSelection({"systems": path, "batch_size": "filter:3"})
        data = selection.open(["O", "H"])
        self.addCleanup(data.close)
        data.add_data_requirements(
            [DataRequirementItem("hessian", 1, must=True, special_shape="hessian")]
        )
        (view,) = data.data_systems
        self.assertTrue(view.pbc)
        np.testing.assert_array_equal(view.get_test()["hessian"][:, 0], [1, 3, 5])
        stats = selection.neighbor_data(["O", "H"])
        for source in stats.sources:
            self.addCleanup(source.close)
        self.assertEqual(
            [types.shape[1] for _, types, _, _ in stats.iter_neighbor_sets()], [3]
        )
