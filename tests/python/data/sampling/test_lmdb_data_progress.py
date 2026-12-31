# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact LMDB restart state through the shared data system."""

import copy
import json
import shutil
from contextlib import (
    ExitStack,
    closing,
)
from pathlib import (
    Path,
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
    min_pair_dist_requirement,
)
from deepmd.data.group import (
    GroupedDataSystem,
    bind_batches,
)
from deepmd.data.lmdb import (
    prefetch,
    sampling,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.train.loss.ener import (
    EnergyLoss,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _create_lmdb_with_system_ids,
    _create_mixed_nloc_lmdb,
)
from ....cases.paths import (
    REFERENCE,
)
from ...support.lmdb import (
    phantom_hessians,
)


def _system(path: str, **kwargs: Any) -> LmdbDataSystem:
    options = {"batch_size": 2, "seed": 7, "num_workers": 0, **kwargs}
    return LmdbDataSystem(path, ["O", "H"], **options)


def _draw(data: LmdbDataSystem, count: int) -> list[tuple[list[int], int]]:
    """Record frame identity and the consumed pass, not the prefetched pass."""
    return [
        (data.get_batch()["fid"], data.get_batch_pass_length()) for _ in range(count)
    ]


@pytest.fixture
def lmdb_path(tmp_path: Path) -> str:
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
        # Reading statistics and changing the worker count must preserve the
        # same continuation, including an already queued training batch.
        next(original.iter_stat_batches(0))
        assert original.state_dict() == saved
        expected = _draw(original, 12)

        with closing(_system(lmdb_path, num_workers=2 - workers, seed=seed)) as resumed:
            resumed.load_state_dict(saved)
            assert resumed.state_dict() == saved
            assert _draw(resumed, 12) == expected


def test_same_path_and_transaction_with_changed_layout(
    lmdb_path: str, tmp_path: Path
) -> None:
    with closing(_system(lmdb_path)) as original:
        original.get_batch()
        saved = original.state_dict()
    Path(lmdb_path).rename(tmp_path / "previous")
    _create_lmdb(lmdb_path, nframes=10, natoms=9)
    with closing(_system(lmdb_path)) as replaced:
        with pytest.raises(ValueError, match="layout"):
            replaced.load_state_dict(saved)


def test_uniform_group_uses_upcoming_short_batch(tmp_path: Path) -> None:
    first = _create_lmdb(str(tmp_path / "first"), nframes=3, natoms=6)
    second = _create_lmdb(str(tmp_path / "second"), nframes=4, natoms=9)
    with closing(
        GroupedDataSystem(
            [_system(first, seed=1), _system(second)],
            [None, None],
            seed=1,
            uniform=True,
        )
    ) as group:
        assert group.get_batch()["coord"].shape == (2, 6, 3)
        # With one pending frame against two, the first source has weight
        # 2/3. Its nominal share from the mean batch lengths would be 4/7.
        reference = np.random.default_rng()
        reference.bit_generator.state = group.state_dict()["rng"]
        assert 4 / 7 < reference.random() < 2 / 3
        assert group.get_batch()["coord"].shape == (1, 6, 3)


def test_lmdb_progress_size_is_independent_of_frame_count(tmp_path: Path) -> None:
    sizes = []
    for name, frames in (("a", 10), ("b", 1000)):
        path = _create_lmdb(str(tmp_path / name), nframes=frames)
        with closing(_system(path)) as data:
            data.get_batch()
            sizes.append(len(json.dumps(data.state_dict())))
    assert abs(sizes[0] - sizes[1]) < 16


def test_stateful_transform_runs_only_on_consumed_frames(lmdb_path: str) -> None:
    visits = []

    def transform(frame: dict[str, Any], index: int) -> dict[str, Any]:
        visits.append(index)
        frame["coord"] = np.zeros_like(frame["coord"])
        return frame

    with closing(_system(lmdb_path, num_workers=2)) as data:
        requirement = min_pair_dist_requirement(0.1)
        assert requirement is not None
        data.add_data_requirements([requirement])
        data.get_batch()
        pending = data.peek_batch()
        assert pending is not None
        data.set_frame_transform(transform)
        first = data.get_batch()
        assert first["fid"] == pending["fid"]
        np.testing.assert_array_equal(first["coord"], 0)
        np.testing.assert_allclose(first["pair_margin"], pending["pair_margin"])
        assert data.peek_batch() is None
        np.testing.assert_array_equal(visits, first["fid"])
        second = data.get_batch()
        np.testing.assert_array_equal(
            visits, np.concatenate([first["fid"], second["fid"]])
        )


def _v1_progress(name: str, *paths: str) -> dict[str, Any]:
    """Bind the original scalar-group cursor to the local fixture locations."""
    state = json.loads((REFERENCE / "lmdb_progress.json").read_text())[name]
    for child, path in zip(state.get("children", [state]), paths, strict=True):
        child["config"]["path"] = str(Path(path).resolve())
    return state


def test_restore_scalar_sampler_groups(tmp_path: Path) -> None:
    """A v1 mid-pass cursor retains its original label-group order."""
    path = _create_lmdb(str(tmp_path / "mixed.lmdb"), nframes=8)
    with lmdb.open(path) as environment, environment.begin(write=True) as txn:
        for index in range(1, 8, 2):
            key = format(index, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            if index % 4 == 1:
                frame["atomic_dipole"] = frame["forces"]
            del frame["forces"]
            txn.put(key, msgpack.packb(frame, use_bin_type=True))

    with closing(LmdbDataReader(path, ["O", "H"], batch_size=2)) as reader:
        reader.add_data_requirements(
            [
                DataRequirementItem("force", 3, atomic=True),
                DataRequirementItem("atomic_dipole", 3, atomic=True),
            ]
        )
        sampler = sampling.LmdbBatchSampler(reader, shuffle=False, seed=7)
        with closing(
            prefetch.LmdbBatchIterator(reader, sampler, num_workers=0)
        ) as batches:
            state = batches.state_dict()
            assert next(batches)["fid"] == [0, 1]
            saved = _v1_progress("scalar", path)
            batches.load_state_dict(saved)
            batch = next(batches)
            assert batch["fid"] == [1, 3]
            np.testing.assert_array_equal(batch["find_atom_dipole"], [1, 0])
            saved = batches.state_dict()
            assert next(batches)["fid"] == [4, 6]
            batches.load_state_dict(saved)
            assert next(batches)["fid"] == [4, 6]
            assert next(batches)["fid"] == [5, 7]
            assert next(batches)["fid"] == [0, 2]
            batches.load_state_dict(state)
            assert next(batches)["fid"] == [0, 1]


def test_restore_is_lazy_until_trainer_configuration(tmp_path: Path) -> None:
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
    with ExitStack() as stack:
        original = stack.enter_context(closing(_system(path, **options)))
        original.add_data_requirements(requirements)
        original.use_ragged_batches(True)
        _draw(original, 3)
        saved = original.state_dict()
        expected = _draw(original, 15)

        with patch.object(
            sampling, "_build_all_batches", side_effect=AssertionError("sampled")
        ):
            resumed = stack.enter_context(closing(_system(path, **options)))
            with patch.object(
                resumed._reader, "decode_batch", side_effect=AssertionError("decoded")
            ):
                resumed.load_state_dict(saved)
                assert resumed.state_dict() == saved
                resumed.add_data_requirements(requirements)
                resumed.use_ragged_batches(True)
        assert _draw(resumed, 15) == expected


@pytest.mark.parametrize("workers,consumed", [(0, 5), (2, 4), (2, 6), (0, 9)])
def test_ragged_mixed_pass_lengths(tmp_path, workers, consumed):
    """A five-batch pass followed by a four-batch pass retains its boundary."""
    path = _create_mixed_nloc_lmdb(str(tmp_path / "mixed.lmdb"))
    options = {"batch_size": "mix:24", "seed": 1, "num_workers": workers}
    with closing(_system(path, **options)) as original:
        original.use_ragged_batches(True)
        built_epochs: list[int] = []
        build_pass = sampling.LmdbBatchSampler._build_pass

        def record_build(sampler: sampling.LmdbBatchSampler) -> Any:
            built_epochs.append(sampler._epoch)
            return build_pass(sampler)

        with patch.object(sampling.LmdbBatchSampler, "_build_pass", record_build):
            history = _draw(original, consumed)
            assert history[0][1] == 5
            if consumed == 5 and workers == 0:
                # Synchronous consumption rolls the cursor without building the next epoch.
                assert built_epochs == [0]
                assert original.get_batch_pass_length() == 5
            if consumed > 5:
                assert history[5][1] == 4
            saved = original.state_dict()
            if consumed == 5:
                peeked = original.peek_batch()
                assert peeked is not None
                assert original.state_dict() == saved
                assert original.get_batch_pass_length() == 5
        expected = _draw(original, 15)
        if consumed == 5:
            assert peeked["fid"] == expected[0][0]
        with closing(_system(path, **options)) as resumed:
            resumed.load_state_dict(saved)
            resumed.use_ragged_batches(True)
            assert resumed.get_batch_pass_length() == expected[0][1]
            assert _draw(resumed, 15) == expected


def _group_snapshot(data: GroupedDataSystem) -> tuple[Any, ...]:
    """Capture a grouped draw and all cursor-visible planning state."""
    batch = data.get_batch()
    state = data.state_dict()
    return (
        batch["fid"],
        data.get_batch_pass_length(),
        data.sys_probs.tolist(),
        state,
    )


def _bind_ragged_group(
    configs: list[dict[str, Any]],
    *,
    seed: int,
    rank: int = 0,
    world_size: int = 1,
) -> GroupedDataSystem:
    data = DataSelection(configs).open(
        ["O", "H"], seed=seed, rank=rank, world_size=world_size
    )
    assert isinstance(data, GroupedDataSystem)
    bind_batches(data, [DataRequirementItem("energy", 1)], ragged=True, transform=None)
    return data


def test_grouped_ragged_boundary_restart_and_prefetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group pass planning follows consumed cursors across restart and prefetch."""
    first = _create_lmdb_with_system_ids(
        str(tmp_path / "first.lmdb"), [2, 2], natoms=[2, 3]
    )
    second = _create_lmdb_with_system_ids(
        str(tmp_path / "second.lmdb"), [2, 2], natoms=[2, 3]
    )
    configs = [
        {
            "systems": [first, second],
            "batch_size": "mix:5",
            "auto_prob": "prob_sys_size",
        }
    ]
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "2")
    with closing(_bind_ragged_group(configs, seed=6)) as original:
        initial = original.get_epoch_batch_counts(1)
        probabilities = original.sys_probs
        for _ in range(17):
            original.get_batch()
        saved = original.state_dict()
        assert saved["remaining"] == 0
        assert [(c["epoch"], c["batch_index"]) for c in saved["children"]] == [
            (3, 0),
            (5, 0),
        ]
        # Diagnostic reads at a pass boundary must leave continuation intact.
        with preserve_training_data_progress({"task": original}):
            for _ in range(3):
                original.get_batch()
        assert original.state_dict() == saved
        expected = [_group_snapshot(original) for _ in range(12)]
        assert expected[0][3]["pass_length"] == 4

    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    with closing(_bind_ragged_group(configs, seed=6)) as resumed:
        resumed.prepare_initial_epoch(saved)
        np.testing.assert_array_equal(resumed.sys_probs, probabilities)
        np.testing.assert_array_equal(resumed.get_epoch_batch_counts(1), initial)
        resumed.load_state_dict(saved)
        assert resumed.state_dict() == saved
        assert [_group_snapshot(resumed) for _ in range(12)] == expected


@pytest.mark.parametrize("auto_prob", ["prob_sys_size", "prob_uniform"])
@pytest.mark.parametrize("nested", [False, True])
def test_nested_grouped_ragged_restart_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auto_prob: str,
    nested: bool,
) -> None:
    """Flat and nested variable-length LMDB groups match after any restart point."""
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    first = _create_mixed_nloc_lmdb(str(tmp_path / "a.lmdb"))
    second = _create_mixed_nloc_lmdb(str(tmp_path / "b.lmdb"))
    configs = [
        {"systems": [first, second], "batch_size": "mix:24", "auto_prob": auto_prob}
    ]
    if nested:
        configs.append(
            {"systems": first, "batch_size": "mix:24", "auto_prob": auto_prob}
        )
    world_size = 2 if (nested and auto_prob == "prob_sys_size") else 1
    for rank in range(world_size):
        with (
            closing(
                _bind_ragged_group(configs, seed=0, rank=rank, world_size=world_size)
            ) as original,
            closing(
                _bind_ragged_group(configs, seed=0, rank=rank, world_size=world_size)
            ) as resumed,
        ):
            states: list[dict[str, Any]] = []
            history: list[tuple[Any, ...]] = []
            initial = original.get_epoch_batch_counts(world_size)
            probabilities = original.sys_probs
            for _ in range(25):
                states.append(original.state_dict())
                history.append(_group_snapshot(original))
            boundary = next(i for i in range(1, 15) if states[i]["remaining"] == 0)
            if not nested and auto_prob == "prob_sys_size":
                # The initial pass packs four batches per source. Both sources
                # have five batches at the first group boundary.
                np.testing.assert_array_equal(initial, [4, 4])
                assert history[boundary][1] == 10
            for start in (boundary - 1, boundary):
                resumed.prepare_initial_epoch(states[start])
                np.testing.assert_array_equal(resumed.sys_probs, probabilities)
                np.testing.assert_array_equal(
                    resumed.get_epoch_batch_counts(world_size), initial
                )
                resumed.load_state_dict(states[start])
                assert resumed.state_dict() == states[start]
                for offset in range(10):
                    assert _group_snapshot(resumed) == history[start + offset]


def test_grouped_checkpoint_resumes_without_replaying_prior_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restoring at an epoch boundary or mid-pass never replays an earlier epoch."""
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    first = _create_lmdb_with_system_ids(
        str(tmp_path / "c.lmdb"), [2, 2], natoms=[2, 3]
    )
    second = _create_lmdb_with_system_ids(
        str(tmp_path / "d.lmdb"), [2, 2], natoms=[2, 3]
    )
    configs = [
        {
            "systems": [first, second],
            "batch_size": "mix:5",
            "auto_prob": "prob_sys_size",
        }
    ]
    with closing(_bind_ragged_group(configs, seed=6)) as reference:
        for _ in range(17):
            reference.get_batch()
        boundary_state = copy.deepcopy(reference.state_dict())
        expected = [_group_snapshot(reference) for _ in range(10)]

    with closing(_bind_ragged_group(configs, seed=6)) as resumed:
        built: list[tuple[str, int]] = []
        build_pass = sampling.LmdbBatchSampler._build_pass

        def record_build(sampler: sampling.LmdbBatchSampler) -> Any:
            built.append((Path(sampler._reader.lmdb_path).name, sampler._epoch))
            return build_pass(sampler)

        with patch.object(sampling.LmdbBatchSampler, "_build_pass", record_build):
            resumed.load_state_dict(boundary_state)
            assert built == []
            actual = [_group_snapshot(resumed) for _ in range(10)]
        assert actual == expected
        # Children start at epochs 3 and 5; earlier epochs must never be rebuilt.
        assert all(epoch >= 3 for name, epoch in built if name == "c.lmdb")
        assert all(epoch >= 5 for name, epoch in built if name == "d.lmdb")

    # The saved pass length fixes the number of remaining draws even when
    # the next epoch packs fewer batches.
    legacy_midpass = _v1_progress("grouped", first, second)
    with (
        closing(_bind_ragged_group(configs, seed=6)) as resumed_a,
        closing(_bind_ragged_group(configs, seed=6)) as resumed_b,
    ):
        resumed_a.load_state_dict(legacy_midpass)
        assert [resumed_a.get_batch()["fid"] for _ in range(2)] == [[3, 0], [0, 2]]
        midpoint = resumed_a.state_dict()
        assert midpoint["pass_length"] == 6
        assert midpoint["remaining"] == 3
        tail_a = [_group_snapshot(resumed_a) for _ in range(12)]
        assert [batch[0] for batch in tail_a[:5]] == [
            [2],
            [3, 1],
            [3, 0],
            [3, 1],
            [1, 2],
        ]
        resumed_b.load_state_dict(midpoint)
        tail_b = [_group_snapshot(resumed_b) for _ in range(12)]
        assert tail_a == tail_b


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
    lmdb_path: str, world_size: int, diagnostic_reads: int
) -> None:
    """Display diagnostics must not rebuild a dataset-sized plan each time."""
    options = {"batch_size": 1, "world_size": world_size}
    with closing(_system(lmdb_path, **options)) as uninterrupted:
        _, expected = _draw(uninterrupted, 2)
    with closing(_system(lmdb_path, **options)) as data:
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
            assert _draw(data, 1)[0] == expected
            data.load_state_dict(saved)
            assert _draw(data, 1)[0] == expected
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


def test_peek_keeps_the_checkpoint_cursor(lmdb_path: str) -> None:
    """Speculative decoding neither consumes a frame nor survives a rewind."""
    with closing(_system(lmdb_path, seed=3, num_workers=1)) as data:
        data.get_batch()
        before = data.state_dict()
        pending = data.peek_batch()
        assert pending is not None and data.state_dict() == before
        expected = {key: np.array(pending[key], copy=True) for key in ("fid", "coord")}
        consumed = data.get_batch()
        after = data.state_dict()
        assert after != before
        following = data.peek_batch()
        assert following is not None and data.state_dict() == after
        assert not np.array_equal(following["fid"], expected["fid"])
        data.load_state_dict(before)
        assert data.state_dict() == before
        replay = data.get_batch()
        assert data.state_dict() == after
        for batch in (consumed, replay):
            for key, value in expected.items():
                np.testing.assert_array_equal(batch[key], value, err_msg=key)


def _bind_projections(
    dataset: LmdbDataSystem | GroupedDataSystem, *, validation: bool = False
) -> None:
    loss = EnergyLoss(
        starter_learning_rate=1.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
        start_pref_pf=1.0,
        limit_pref_pf=1.0,
        hvp={"num_probes": 2},
    )

    split = "validation" if validation else "training"
    bind_batches(
        dataset,
        loss.label_requirement,
        ragged=not validation,
        transform=loss.frame_transform(
            dataset.type_map, f"task/{split}", validation=validation
        ),
    )


@pytest.fixture(scope="module")
def projection_sources(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    root = tmp_path_factory.mktemp("projection_sources")
    path = phantom_hessians(root)
    replica = str(shutil.copytree(path, root / "other" / "renamed.lmdb"))
    return path, replica


def test_projected_labels_follow_the_consumed_draw(
    projection_sources: tuple[str, str],
) -> None:
    """A peek and restart reproduce the probes and hand-computed projection."""
    path, _ = projection_sources
    with closing(_system(path, batch_size="mix:120", num_workers=2)) as data:
        _bind_projections(data)
        with patch.object(
            prefetch, "_merge_worker_chunks", wraps=prefetch._merge_worker_chunks
        ) as merge:
            first = data.get_batch()
            assert len(merge.call_args.args[0]) == 2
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
        _bind_projections(resumed)
        stats = next(resumed.iter_stat_batches(0))
        assert stats["find_atom_energy"] and "atom_energy" in stats
        restored = resumed.get_batch()
        for name in ("hvp_probe", "hvp"):
            np.testing.assert_array_equal(restored[name], pending[name])


def test_source_identity_controls_projection_stream(
    projection_sources: tuple[str, str],
) -> None:
    """Copies retain the same projections. Logical sources draw independently."""
    path, replica = projection_sources
    with closing(_system(path, batch_size="mix:120")) as original:
        _bind_projections(original)
        first = original.get_batch()
    readers = [_system(replica, batch_size="mix:120") for _ in range(2)]
    with closing(GroupedDataSystem(readers, [None, None], seed=7)) as group:
        _bind_projections(group)
        copied, independent = (reader.get_batch() for reader in readers)
        for name in ("fid", "hvp_probe", "hvp"):
            np.testing.assert_array_equal(first[name], copied[name])
        np.testing.assert_array_equal(copied["fid"], independent["fid"])
        assert not np.array_equal(copied["hvp_probe"], independent["hvp_probe"])


def test_validation_probes_follow_frame_ids(
    projection_sources: tuple[str, str],
) -> None:
    """Validation probes ignore the batch, worker count and physical path."""
    path, replica = projection_sources
    with closing(_system(path, batch_size="mix:120")) as validation:
        _bind_projections(validation, validation=True)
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
        _bind_projections(other, validation=True)
        by_id = {fid: row for row, fid in enumerate(fixed["fid"])}
        for _ in range(other.get_batch_pass_length()):
            batch = other.get_batch()
            rows = [by_id[fid] for fid in batch["fid"]]
            for name in ("hvp_probe", "hvp"):
                np.testing.assert_array_equal(
                    batch[name], fixed[name][rows, : batch[name].shape[1]]
                )


def test_auto_prob_targets_are_reproduced_and_validated(tmp_path: Path) -> None:
    single = _create_lmdb(str(tmp_path / "single.lmdb"))
    with pytest.raises(ValueError, match="system range"):
        _system(single, auto_prob_style="prob_sys_size;0:2:1")
    path = _create_lmdb_with_system_ids(str(tmp_path / "weighted.lmdb"), [4, 8])
    with pytest.raises(ValueError, match="positive weight"):
        _system(path, auto_prob_style="prob_sys_size;0:1:0;1:2:1")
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


def test_different_dataset_is_rejected(lmdb_path: str, tmp_path: Path) -> None:
    other = str(shutil.copytree(lmdb_path, tmp_path / "renamed.lmdb"))
    with closing(_system(lmdb_path)) as original, closing(_system(other)) as resumed:
        with pytest.raises(ValueError, match="path"):
            resumed.load_state_dict(original.state_dict())
