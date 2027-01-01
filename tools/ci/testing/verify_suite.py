# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify pytest evidence without importing pytest or the tested package."""

from __future__ import (
    annotations,
)

import hashlib
import json
import math
import os
import time
from collections import (
    Counter,
)
from itertools import (
    chain,
)
from statistics import (
    median,
)

_IDENTITY = (
    "plan",
    "target",
    "suite",
    "resource",
    "filename",
    "sha256",
    "revision",
    "tree",
    "run_id",
    "attempt",
    "environment",
)


def job_identity() -> dict[str, str]:
    """Identify a runner invocation independently of its display name."""
    return {
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        "job_id": os.environ.get("GITHUB_JOB", ""),
        "check_id": os.environ.get("CI_CHECK_ID", ""),
    }


def digest(record: dict) -> str:
    """Bind a report to its inputs across JSON serialization and transport."""
    data = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _check_seconds(*times: float) -> None:
    if any(value < 0 or not math.isfinite(value) for value in times):
        raise ValueError(f"expected finite nonnegative durations, got {times}")


def suite_identity(plan: dict, artifact: dict, suite: str) -> dict:
    """Resolve a planned consumer of a specific build from the current attempt."""
    target = artifact["target"]
    resource = plan["targets"][target]["suites"][suite]["resource"]
    if artifact["revision"] != plan["revision"]:
        raise ValueError(f"{target}: artifact belongs to a different revision")
    identity = {
        "plan": digest(plan),
        "target": target,
        "suite": suite,
        "resource": resource,
        "filename": artifact["filename"],
        "sha256": artifact["sha256"],
        **{key: plan[key] for key in ("revision", "tree", "run_id", "attempt")},
    }
    if not all(identity.values()):
        raise ValueError(f"{target}/{suite}: incomplete run or artifact identity")
    return identity


def verify_collection(suite: dict, discovered: dict, collected: dict) -> None:
    """Reconstruct eligibility from unfiltered node IDs and their CI markers."""
    include = set(suite.get("include_markers", ()))
    exclude = set(suite.get("exclude_markers", ()))
    required = set(suite["required"]) if suite.get("exact") else None
    seen = set()
    eligible = {}
    for path, entries in discovered.items():
        if not entries:
            raise ValueError(f"{path}: no test cases discovered")
        for node, markers in entries:
            if node in seen or not node.startswith(f"{path}::"):
                raise ValueError(f"{path}: duplicate or inconsistent node ID {node}")
            seen.add(node)
            tags = set(markers)
            if sum(mark.endswith("_ci") for mark in tags) > 1:
                raise ValueError(f"{node}: conflicting CI markers {markers}")
            if required is not None and node not in required:
                continue
            if (not include or include & tags) and not exclude & tags:
                eligible.setdefault(path, []).append(node)
    # Fixture grouping can reorder cases between discovery and selection.
    if not collected or eligible.keys() != collected.keys():
        raise ValueError("empty collection or unexplained file deselection")
    for path, ids in eligible.items():
        if Counter(ids) != Counter(collected[path]):
            raise ValueError(f"{path}: selection differs from planned markers")


def verify_assignment(plan: dict, artifact: dict, assignment: dict) -> None:
    """Compare the independent collection with both the plan and the partition."""
    name = assignment["suite"]
    identity = suite_identity(plan, artifact, name)
    if any(assignment[key] != value for key, value in identity.items()):
        raise ValueError(f"{name}: different plan, attempt or artifact")
    suite = plan["targets"][identity["target"]]["suites"][name]
    _check_seconds(assignment["collection_seconds"], assignment["independent_seconds"])
    if assignment["previous_shard_seconds"] is not None:
        _check_seconds(*assignment["previous_shard_seconds"])
    if not assignment["collection"]:
        raise ValueError(f"{name}: missing collection identity")
    if assignment["environment"].get("resource") != identity["resource"]:
        raise ValueError(
            f"{name}: installation environment differs from planned resource"
        )
    discovered = assignment["discovered"]
    if Counter(suite["paths"]) != Counter(discovered.keys()):
        raise ValueError(f"{name}: discovered files differ from the plan")
    collected = assignment["collected"]
    verify_collection(suite, discovered, collected)
    expected = Counter(chain.from_iterable(collected.values()))
    if missing := set(suite["required"]) - expected.keys():
        raise ValueError(f"{name}: missing required test {min(missing)}")
    groups = assignment["groups"]
    grouped = Counter(chain.from_iterable(groups.values()))
    if not all(groups.values()) or grouped != expected:
        raise ValueError(f"{name}: groups do not partition the independent collection")
    shards = assignment["shards"]
    if not all(shards) or Counter(chain.from_iterable(shards)) != expected:
        raise ValueError(f"{name}: shards do not partition the independent collection")
    owners = {node: index for index, shard in enumerate(shards) for node in shard}
    for group, ids in groups.items():
        if len({owners[node] for node in ids}) != 1:
            raise ValueError(f"{name}: shards split group {group}")


def verify_report(assignment: dict, report: dict) -> dict[str, float]:
    """Require one successful setup, call and teardown per selected test."""
    index = report["shard"]
    if not 1 <= index <= len(assignment["shards"]):
        raise ValueError(f"invalid shard {index}")
    if report["assignment"] != digest(assignment) or any(
        report[key] != assignment[key] for key in _IDENTITY
    ):
        raise ValueError(f"shard {index}: assignment, environment or artifact changed")
    if report["exitstatus"] != 0:
        raise ValueError(f"shard {index}: pytest exited with {report['exitstatus']}")
    _check_seconds(report["elapsed"], report["setup_seconds"])
    expected = assignment["shards"][index - 1]
    if Counter(report["selected"]) != Counter(expected):
        raise ValueError(f"shard {index}: selection differs from assignment")

    completed = Counter()
    seconds = dict.fromkeys(expected, 0.0)
    for result in report["phases"]:
        node, phase = result["nodeid"], result["phase"]
        if result["outcome"] != "passed":
            raise ValueError(f"{node}: {phase} {result['outcome']}")
        duration = result["seconds"]
        _check_seconds(duration)
        if node not in seconds:
            raise ValueError(f"shard {index}: unexpected test {node}")
        completed[node, phase] += 1
        seconds[node] += duration
    required = Counter(
        (node, phase) for node in expected for phase in ("setup", "call", "teardown")
    )
    if completed != required:
        raise ValueError(f"shard {index}: missing or duplicate test phases")
    return seconds


def verify_suite(
    plan: dict, artifact: dict, assignment: dict, reports: list[dict]
) -> dict:
    """Verify one suite before retaining timings for subsequent assignments."""
    started = time.perf_counter()
    verify_assignment(plan, artifact, assignment)
    expected = range(1, len(assignment["shards"]) + 1)
    if Counter(report["shard"] for report in reports) != Counter(expected):
        raise ValueError(f"{assignment['suite']}: missing or duplicate shard reports")

    seconds = {}
    setup = []
    elapsed = []
    for report in reports:
        measured = verify_report(assignment, report)
        seconds.update(measured)
        elapsed.append(report["elapsed"])
        setup.append(max(0.0, report["elapsed"] - math.fsum(measured.values())))

    previous = assignment["previous_shard_seconds"]
    variation = 0.0
    if previous is not None:
        actual = [
            math.fsum(seconds[node] for node in nodes) for nodes in assignment["shards"]
        ]
        variation = max(
            abs(measured - estimated)
            for measured, estimated in zip(actual, previous, strict=True)
        )
    return {
        "target": assignment["target"],
        "suite": assignment["suite"],
        "sha256": assignment["sha256"],
        "passed": len(seconds),
        "longest_seconds": max(elapsed),
        "median_seconds": median(elapsed),
        "worker_seconds": math.fsum(elapsed) + assignment["independent_seconds"],
        "setup_seconds": math.fsum(report["setup_seconds"] for report in reports),
        "history": {
            "target": assignment["target"],
            "suite": assignment["suite"],
            "environment": assignment["environment"],
            "collected": assignment["groups"],
            "timings": {
                "seconds": seconds,
                "setup": median(setup),
                "collection": assignment["collection_seconds"],
                "variation": variation,
                "merge": time.perf_counter() - started,
            },
        },
    }
