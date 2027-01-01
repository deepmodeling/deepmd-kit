# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check joint scheduling and worker accounting independently of job names."""

from tools.ci.scheduling.balance import (
    Capacity,
    Timings,
    _allocate_slots,
    assign_shards,
    record_timings,
)


def test_balance_whole_files_on_the_critical_path() -> None:
    files = {"a": ["a1", "a2"], "b": ["b"], "c": ["c"], "d": ["d"]}
    seconds = {"a1": 5, "a2": 4, "b": 8, "c": 4, "d": 3}
    timings = Timings(seconds, setup=2)
    assert assign_shards(files, timings, Capacity(2)) == [
        ["a1", "a2", "d"],
        ["b", "c"],
    ]
    single = [["a1", "a2", "b", "c", "d"]]
    assert assign_shards(files, Timings({}), Capacity(4)) == single
    assert assign_shards(files, timings, Capacity(2, queue=(0, 22))) == single
    assert assign_shards(files, timings, Capacity(2, critical_path=27)) == single
    costly = Timings(seconds, collection=10, variation=2)
    assert assign_shards(files, costly, Capacity(2)) == single


def test_independent_case_estimate() -> None:
    """A new parameter inherits the file's measured cost before the suite median."""
    old, new = "freeze.py::test_model[0]", "freeze.py::test_model[1]"
    groups = {old: [old], new: [new], "other.py": ["a", "b", "c"]}
    timings = Timings({old: 100, "a": 1, "b": 1, "c": 1})
    shards = assign_shards(groups, timings, Capacity(2, critical_path=110))
    assert len(shards) == 2
    assert all((old in shard) != (new in shard) for shard in shards)


def test_joint_capacity() -> None:
    """Only dependent workers queue again, even with a single slot per pool."""
    files = {"a": ["a"], "b": ["b"]}
    timing = Timings({"a": 480, "b": 480}, setup=60, collection=60)
    assert assign_shards(files, timing, Capacity(2, (900, 900))) == [["a", "b"]]
    targets = {
        name: {"suites": {"scientific": {"resource": resource}}}
        for name, resource in (
            ("portable", "cpu"),
            ("native-cpu", "cpu"),
            ("cu126", "gpu"),
            ("cu130", "gpu"),
        )
    }
    samples = {
        name: {"collected": files, "timings": {"seconds": dict.fromkeys(files, cost)}}
        for name, cost in zip(targets, [20, 1, 10, 10], strict=True)
    }
    plan = {"targets": targets, "slots": {"cpu": 1, "gpu": 1}}
    result = _allocate_slots(plan, samples)
    assert {name: cap.slots for name, cap in result.items()} == dict.fromkeys(
        targets, 1
    )
    plan["slots"] = {"cpu": 3, "gpu": 2}
    result = _allocate_slots(plan, samples)
    assert {name: cap.slots for name, cap in result.items()} == dict.fromkeys(
        targets, 1
    ) | {"portable": 2}


def test_timing_identity() -> None:
    batch = {"run_id": "9", "attempt": "2"}
    plan = batch | {"targets": {"portable": {}}}

    def record(role: str, check: int, shard: int = 0) -> dict:
        return {
            "job": batch | {"job_id": role, "check_id": str(check)},
            "suite": "scientific",
            "target": "portable",
            "shard": shard,
            "independent_seconds": 1,
        }

    def job(check: int, start: int, end: int) -> dict:
        return {
            "run_id": 9,
            "run_attempt": 2,
            "name": "same title",
            "check_run_url": f"https://example.org/check-runs/{check}",
            "conclusion": "success",
            "created_at": f"2025-01-01T00:00:{start - 1:02}Z",
            "started_at": f"2025-01-01T00:00:{start:02}Z",
            "completed_at": f"2025-01-01T00:00:{end:02}Z",
        }

    jobs = [job(1, 1, 3), job(2, 3, 6), job(3, 12, 16), job(4, 11, 17), job(5, 2, 9)]
    artifacts = {"portable": record("build_wheel", 1)}
    first = [record("test_python", 2)]
    shards = [record("test_shard", 3, 1), record("test_shard", 4, 2)]

    def measure() -> dict:
        return record_timings(plan, jobs, artifacts, first, shards)

    assert measure()["portable"] == {
        "start": 2,
        "critical_path": 6,
        "occupied": 13,
        "delays": [6, 5],
        "queue": [0, 1, 1],
    }
    jobs[2]["name"] = "renamed"
    del jobs[2]["created_at"]
    assert "queue" not in measure()["portable"]
    jobs.append(jobs[1])
    assert measure() == {}
    jobs.pop()
    jobs[1]["run_attempt"] = 1
    assert measure() == {}
