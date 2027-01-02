# SPDX-License-Identifier: LGPL-3.0-or-later
"""Schedule files and independent fixture groups on CPU and GPU runners."""

import json
import math
from dataclasses import (
    dataclass,
    field,
)
from datetime import (
    datetime,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from statistics import (
    median,
)


@dataclass(frozen=True)
class Timings:
    """Seconds measured on the same target, resource and dependency set.

    Each node contributes setup, call and teardown. File costs cover local
    collection. Worker setup includes startup, downloads, install and warm-up.
    Independent collection and extra aggregation apply only to split runs.
    """

    seconds: dict[str, float]
    setup: float = 0
    collection: float = 0
    merge: float = 0
    variation: float = 0
    files: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Capacity:
    """Concurrent slots after reservations, queue delays and parallel work in seconds."""

    slots: int
    queue: tuple[float, ...] = ()
    critical_path: float = 0


def _schedules(
    collected: dict[str, list[str]], timings: Timings, capacity: Capacity
) -> list[tuple[float, dict[str, int]]]:
    """Compare fixture-preserving schedules from the start of the first worker."""
    nodes = list(chain.from_iterable(collected.values()))
    if not nodes or len(nodes) != len(set(nodes)) or not all(collected.values()):
        raise ValueError("expected nonempty groups and unique collected test IDs")
    delays = sorted(capacity.queue) or [0.0] * capacity.slots
    if capacity.slots < 1 or len(delays) != capacity.slots:
        raise ValueError("expected at least one slot and one queue delay per slot")
    costs = (
        *timings.seconds.values(),
        *timings.files.values(),
        timings.setup,
        timings.collection,
        timings.merge,
        timings.variation,
        *delays,
        capacity.critical_path,
    )
    if any(cost < 0 or not math.isfinite(cost) for cost in costs):
        raise ValueError("expected finite nonnegative times in seconds")
    known = [timings.seconds[node] for node in nodes if node in timings.seconds]
    if not known:
        return [(timings.setup, dict.fromkeys(collected, 0))]

    # A new independent parameter has no group history of its own. Only
    # the first separator identifies the file, as parameter IDs may contain ::.
    by_file: dict[str, list[float]] = {}
    for node in nodes:
        if node in timings.seconds:
            path = node.partition("::")[0]
            by_file.setdefault(path, []).append(timings.seconds[node])
    work = {}
    for path, ids in collected.items():
        local = [timings.seconds[node] for node in ids if node in timings.seconds]
        path_samples = by_file.get(ids[0].partition("::")[0], [])
        estimate = median(local or path_samples or known)
        work[path] = timings.files.get(path, 0) + math.fsum(
            timings.seconds.get(node, estimate) for node in ids
        )
    order = sorted(work, key=lambda path: (-work[path], path))
    candidates = []
    for count in range(1, min(len(work), capacity.slots) + 1):
        # An unsplit suite executes on the collecting worker. Only the
        # additional workers wait for the independent collection to finish.
        finish = delays[:count] if count > 1 else [0.0]
        owners = {}
        for path in order:
            slot = min(range(count), key=finish.__getitem__)
            owners[path] = slot
            finish[slot] += work[path]
        if len(set(owners.values())) != count:
            continue
        elapsed = max(finish) + timings.setup
        if count > 1:
            elapsed += timings.collection + timings.merge
        candidates.append((elapsed, owners))
    return candidates


def assign_shards(
    collected: dict[str, list[str]], timings: Timings, capacity: Capacity
) -> list[list[str]]:
    """Return complete node IDs per shard in their original collection order.

    Files stay together unless tests declare independent groups. Compare
    longest-first assignments against the unsplit suite, charging queue time
    to the critical path only.
    The smallest allocation within measured variation of the fastest schedule
    avoids extra worker setup when another branch limits completion.
    """
    candidates = _schedules(collected, timings, capacity)
    fastest = min(elapsed for elapsed, _ in candidates)
    limit = max(fastest, capacity.critical_path) + timings.variation
    owners = next(allocation for elapsed, allocation in candidates if elapsed <= limit)
    shards: list[list[str]] = [[] for _ in set(owners.values())]
    for path, ids in collected.items():
        shards[owners[path]].extend(ids)
    return shards


def _capacity(sample: dict, slots: int) -> Capacity:
    slots = min(slots, len(sample["collected"]))
    queue = sorted(sample.get("delays", ()))[:slots]
    if queue and len(queue) < slots:
        # Extra slots cannot shorten the observed waits of earlier workers.
        queue.extend([queue[-1]] * (slots - len(queue)))
    return Capacity(slots, tuple(queue), sample.get("critical_path", 0))


def _allocate_slots(plan: dict, samples: dict[str, dict]) -> dict[str, Capacity]:
    """Give each suite the fewest workers that preserve the overall finish time.

    A deadline is feasible if the smallest schedules meeting it fit each
    resource pool. The optimum is one of the measured schedule estimates.
    Wheel readiness and the initial queue position each suite on a common
    timeline. The runner pool queues independent jobs when slots are scarce.
    """
    finish = {}
    deadline = 0.0
    for resource, slots in plan["slots"].items():
        targets = [
            name
            for name, target in plan["targets"].items()
            if target["suites"]["scientific"]["resource"] == resource
        ]
        if not targets:
            continue
        # Reserve one worker per independent suite before allowing fan-out.
        available = max(1, slots - len(targets) + 1)
        for name in targets:
            sample = samples[name]
            timings = Timings(**sample["timings"])
            capacity = _capacity(sample, available)
            choices = _schedules(sample["collected"], timings, capacity)
            start = sample.get("start", 0)
            deadline = max(deadline, start + capacity.critical_path)
            finish[name] = [
                (start + elapsed, len(set(owners.values())))
                for elapsed, owners in choices
            ]
        candidates = sorted({t for name in targets for t, _ in finish[name]})
        for candidate in candidates:
            needed = sum(
                next((n for t, n in finish[name] if t <= candidate), slots + 1)
                for name in targets
            )
            if needed <= max(slots, len(targets)):
                deadline = max(deadline, candidate)
                break
    allocation = {}
    for name, choices in finish.items():
        # Reserve enough workers to meet the deadline. The local assignment
        # can release slots within its measurement variation.
        slots = next(n for t, n in choices if t <= deadline)
        sample = samples[name]
        capacity = _capacity(sample, slots)
        allocation[name] = Capacity(
            slots, capacity.queue, max(0.0, deadline - sample.get("start", 0))
        )
    return allocation


def schedule(
    history: Path | None, slots: int, identity: dict, plan: dict
) -> tuple[Timings, Capacity]:
    """Only pay for independent collection if previous work predicts a gain."""
    if slots < 1:
        raise ValueError("at least one available slot is required")
    if history is None or not history.exists():
        return Timings({}), Capacity(1)
    if history.is_dir():
        paths = {name: history / name / "history.json" for name in plan["targets"]}
        if not all(path.is_file() for path in paths.values()):
            return Timings({}), Capacity(1)
        samples = {name: json.loads(path.read_bytes()) for name, path in paths.items()}
        if any(
            sample["target"] != name
            or sample["suite"] != "scientific"
            or sample["environment"]["resource"]
            != plan["targets"][name]["suites"]["scientific"]["resource"]
            for name, sample in samples.items()
        ):
            return Timings({}), Capacity(1)
        capacity = _allocate_slots(plan, samples)[identity["target"]]
        sample = samples[identity["target"]]
    else:
        sample = json.loads(history.read_bytes())
        capacity = _capacity(sample, slots)
    if any(sample[k] != identity[k] for k in ("target", "suite", "environment")):
        return Timings({}), Capacity(1)
    timings = Timings(**sample["timings"])
    return timings, capacity


def record_timings(
    plan: dict,
    jobs: list[dict],
    artifacts: dict[str, dict],
    assignments: list[dict],
    reports: list[dict],
) -> dict[str, dict]:
    """Join builds and science jobs by check ID within the verified attempt.

    A partial join cannot locate the shared critical path. The queue starts
    after both creation and dependency readiness. Dispatch before creation
    contributes to launch delay but does not occupy a worker.
    """
    batch = (plan["run_id"], plan["attempt"])
    completed = {}
    for job in jobs:
        if job["conclusion"] != "success":
            continue
        if (str(job["run_id"]), str(job["run_attempt"])) != batch:
            continue
        check = (job.get("check_run_url") or "").rpartition("/")[2]
        if not check.isdecimal() or check in completed:
            return {}
        completed[check] = job

    workers = {name: {} for name in plan["targets"]}
    roles = [(name, "build_wheel", 0, artifacts[name]) for name in workers] + [
        (item["target"], "test_python", 0, item)
        for item in assignments
        if item["suite"] == "scientific"
    ]
    split = {
        item["target"]
        for item in assignments
        if item["suite"] == "scientific" and item["independent_seconds"]
    }
    roles.extend(
        (item["target"], "test_shard", item["shard"], item)
        for item in reports
        if item["suite"] == "scientific" and item["target"] in split
    )
    used = set()
    for item in reports:
        if item["suite"] != "scientific" or item["target"] in split:
            continue
        owner = next(
            first
            for first in assignments
            if first["target"] == item["target"] and first["suite"] == "scientific"
        )
        if owner.get("job") != item.get("job"):
            return {}
    for target, role, shard, record in roles:
        identity = record.get("job", {})
        check = identity.get("check_id")
        if (
            check not in completed
            or check in used
            or identity.get("job_id") != role
            or (identity.get("run_id"), identity.get("attempt")) != batch
        ):
            return {}
        used.add(check)
        workers[target][role, shard] = completed[check]

    if not workers:
        return {}
    origin = min(
        datetime.fromisoformat(job["started_at"]) for job in completed.values()
    )
    other = max(
        (
            datetime.fromisoformat(job["completed_at"])
            for key, job in completed.items()
            if key not in used
        ),
        default=origin,
    )
    result = {}
    for target, records in workers.items():
        first = records["test_python", 0]
        start = datetime.fromisoformat(first["started_at"])
        ready = datetime.fromisoformat(records["build_wheel", 0]["completed_at"])
        queue = []
        delays = []
        occupied = []
        for (role, _), job in sorted(records.items()):
            if role == "build_wheel":
                continue
            dependency = (
                ready
                if role == "test_python"
                else datetime.fromisoformat(first["completed_at"])
            )
            begin = datetime.fromisoformat(job["started_at"])
            end = datetime.fromisoformat(job["completed_at"])
            if begin < dependency or end < begin:
                return {}
            occupied.append((end - begin).total_seconds())
            if role == "test_shard":
                delays.append((begin - dependency).total_seconds())
            if job.get("created_at"):
                created = datetime.fromisoformat(job["created_at"])
                queue.append(
                    max(0.0, (begin - max(created, dependency)).total_seconds())
                )
        sample = {
            "start": (start - origin).total_seconds(),
            "critical_path": max(0.0, (other - start).total_seconds()),
            "delays": delays,
            "occupied": sum(occupied),
        }
        if len(queue) == len(occupied):
            sample["queue"] = queue
        result[target] = sample
    return result
