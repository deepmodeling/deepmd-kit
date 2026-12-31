# SPDX-License-Identifier: LGPL-3.0-or-later
"""Balance CI shards by duration without repeating shared test setup.

Each class and each parametrized function form a unit. Units consuming the
same module-scoped fixture run together, including xUnit module setup.
"""

from __future__ import (
    annotations,
)

import argparse
import hashlib
import heapq
import json
import math
import os
import sys
from collections import (
    Counter,
    defaultdict,
)
from dataclasses import (
    dataclass,
    field,
)
from pathlib import (
    Path,
)
from uuid import (
    uuid4,
)

import pytest


@dataclass
class _TestGroup:
    """One CI shard, in collection order."""

    items: list[pytest.Item] = field(default_factory=list)
    estimated_duration: float = 0.0
    unit_count: int = 0


def _unit_keys(items: list[pytest.Item]) -> dict[str, str]:
    """Join classes and functions that share a module fixture, transitively."""
    parents: dict[str, str] = {}
    consumers: dict[tuple[Path, pytest.FixtureDef], str] = {}
    keys: dict[str, str] = {}

    def root(key: str) -> str:
        while key in parents:
            key = parents[key]
        return key

    for item in items:
        if item.nodeid in keys:
            raise pytest.UsageError(f"duplicate CI test node ID: {item.nodeid}")
        if not isinstance(item, pytest.Function):
            keys[item.nodeid] = item.nodeid
            continue
        # The collector ID distinguishes generated classes with an identical
        # Python __qualname__. Parameter IDs can themselves contain "::".
        key = item.parent.nodeid
        if item.cls is None:
            key = f"{key}::{item.originalname}"
        keys[item.nodeid] = key

        # Pytest resolves the innermost definition last, including indirect
        # dependencies and autouse fixtures. A conftest module fixture has a
        # separate lifetime in each consuming file.
        for definitions in item._fixtureinfo.name2fixturedefs.values():
            if not definitions or definitions[-1].scope != "module":
                continue
            first = consumers.setdefault((item.path, definitions[-1]), key)
            left, right = root(first), root(key)
            if left != right:
                parents[max(left, right)] = min(left, right)
    return {nodeid: root(key) for nodeid, key in keys.items()}


def _split_items(
    items: list[pytest.Item],
    durations: dict[str, float],
    splits: int,
) -> list[_TestGroup]:
    """Balance longest units first, breaking ties by unit key and shard index."""
    if splits < 1:
        raise pytest.UsageError("at least one shard is required")
    keys = _unit_keys(items)
    relevant = {
        nodeid: duration
        for nodeid, duration in durations.items()
        if nodeid in keys and duration >= 0 and math.isfinite(duration)
    }
    fallback = math.fsum(relevant.values()) / len(relevant) if relevant else 1.0
    estimates: dict[str, list[float]] = defaultdict(list)
    for nodeid, key in keys.items():
        estimates[key].append(relevant.get(nodeid, fallback))

    # Shard size breaks ties for zero-duration units. The assignment depends
    # only on the collected IDs and estimates, independent of collection order.
    groups = [_TestGroup() for _ in range(min(splits, len(estimates)))]
    heap = [(0.0, 0, index) for index in range(len(groups))]
    owners: dict[str, _TestGroup] = {}
    units = [(math.fsum(times), key) for key, times in estimates.items()]
    for duration, key in sorted(units, key=lambda unit: (-unit[0], unit[1])):
        _, _, index = heapq.heappop(heap)
        group = groups[index]
        owners[key] = group
        group.estimated_duration += duration
        group.unit_count += 1
        heapq.heappush(heap, (group.estimated_duration, group.unit_count, index))

    for item in items:
        owners[keys[item.nodeid]].items.append(item)
    return groups


class _Partition:
    """Record the reference collection or execute one of its shards."""

    def __init__(self, directory: Path, group: int, *, collect: bool) -> None:
        self.directory = directory
        self.group = group
        self.collect = collect
        self.plan_path = self.directory / "plan.json"
        self.groups: list[list[str]] = []
        if not collect:
            self.plan_bytes = self.plan_path.read_bytes()
            self.plan_digest = hashlib.sha256(self.plan_bytes).hexdigest()
        self.skipped_modules: dict[str, str] = {}
        self.skips: dict[str, str] = {}
        self.durations: dict[str, float] = defaultdict(float)
        self.passed: set[str] = set()

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            # The checkout path can differ across runners in one matrix.
            reason = report.longrepr
            if isinstance(reason, tuple):
                reason = reason[2]
            self.skipped_modules[report.nodeid] = str(reason)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        if self.collect:
            cache = self.directory / "durations.json"
            timings = json.loads(cache.read_text()) if cache.exists() else {}
            groups = _split_items(items, timings, self.group)
            if not groups:
                raise pytest.UsageError("no tests selected for the CI plan")
            self.groups = [[item.nodeid for item in group.items] for group in groups]
            return

        data = json.loads(self.plan_bytes)
        groups = data["groups"]
        if not 1 <= self.group <= len(groups):
            raise pytest.UsageError(f"invalid shard number {self.group}")
        if data["commit"] != os.environ.get("GITHUB_SHA"):
            raise pytest.UsageError("test plan and checkout have different commits")
        if data["wheel"] != os.environ.get("CI_WHEEL_ID"):
            raise pytest.UsageError("the installed wheel differs from the test plan")
        self._check_collection(items, groups, data["skipped_modules"])
        selected = set(groups[self.group - 1])
        config.hook.pytest_deselected(
            items=[item for item in items if item.nodeid not in selected]
        )
        items[:] = [item for item in items if item.nodeid in selected]

    def _check_collection(
        self,
        items: list[pytest.Item],
        groups: list[list[str]],
        planned_skips: dict[str, str],
    ) -> None:
        expected = Counter(node for group in groups for node in group)
        actual = Counter(item.nodeid for item in items)
        if actual == expected and self.skipped_modules == planned_skips:
            return
        differences = []
        for label, delta in (
            ("missing", expected - actual),
            ("extra", actual - expected),
        ):
            if delta:
                differences.append(
                    f"{label} {sum(delta.values())} (first: {min(delta)})"
                )
        changed = [
            module
            for module in planned_skips.keys() | self.skipped_modules.keys()
            if planned_skips.get(module) != self.skipped_modules.get(module)
        ]
        if changed:
            differences.append(
                f"changed module skips {len(changed)} (first: {min(changed)})"
            )
        raise pytest.UsageError("Collection changed: " + ", ".join(differences))

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        # The parent call already includes each subtest's duration and result.
        if isinstance(report, getattr(pytest, "SubtestReport", ())):
            return
        self.durations[report.nodeid] += report.duration
        if report.skipped:
            self.passed.discard(report.nodeid)
            self.skips[report.nodeid] = str(report.longrepr)
        elif report.when == "call" and report.passed:
            self.passed.add(report.nodeid)

    def run(self, args: list[str]) -> int:
        """Invalidate the previous result before pytest and publish its final status."""
        if self.collect:
            self.plan_path.unlink(missing_ok=True)
            status = pytest.main([*args, "--collect-only"], plugins=[self])
            # Collection hooks can see a partial set of items after an import error.
            if status != pytest.ExitCode.OK:
                return status
            if not self.groups:
                return pytest.ExitCode.NO_TESTS_COLLECTED
            plan = {
                "collection": uuid4().hex,
                "commit": os.environ.get("GITHUB_SHA"),
                "wheel": os.environ.get("CI_WHEEL_ID"),
                "groups": self.groups,
                "skipped_modules": self.skipped_modules,
            }
            self.plan_path.write_text(json.dumps(plan))
            return status

        path = self.directory / f"shard-{self.group}.json"
        path.unlink(missing_ok=True)
        status = pytest.main(args, plugins=[self])
        if status == pytest.ExitCode.OK and not self.passed:
            status = pytest.ExitCode.NO_TESTS_COLLECTED
        report = {
            "exitstatus": int(status),
            "plan": self.plan_digest,
            "skipped": self.skips,
            "passed": sorted(self.passed),
            "durations": self.durations,
        }
        path.write_text(json.dumps(report))
        return status


def _merge(directory: Path) -> None:
    """Validate coverage against the original collection before caching timings."""
    plan = (directory / "plan.json").read_bytes()
    data = json.loads(plan)
    if data["commit"] != os.environ.get("GITHUB_SHA"):
        raise ValueError("test reports belong to another commit")
    digest = hashlib.sha256(plan).hexdigest()
    durations: dict[str, float] = {}
    if len(list(directory.glob("shard-*.json"))) != len(data["groups"]):
        raise ValueError("missing or unexpected shard reports")
    for index, expected in enumerate(data["groups"], 1):
        report = json.loads((directory / f"shard-{index}.json").read_text())
        if report["exitstatus"]:
            raise ValueError(f"shard {index} failed with status {report['exitstatus']}")
        if report["plan"] != digest:
            raise ValueError(f"shard {index} used a different plan")
        measured = report["durations"]
        passed, skipped = report["passed"], report["skipped"]
        if not passed or Counter(expected) != Counter(passed) + Counter(skipped.keys()):
            raise ValueError(f"shard {index} has incomplete results or no passes")
        if set(measured) != set(expected) or durations.keys() & measured.keys():
            raise ValueError(f"shard {index} has missing or duplicate test IDs")
        durations.update(measured)
        sys.stdout.write(
            f"Shard {index}: {len(passed)} passed, {len(skipped)} skipped, "
            f"{sum(measured.values()):.1f} s\n"
        )
    sys.stdout.write(
        f"{data['commit'] or 'local'}: {len(durations)} tests, "
        f"{len(data['skipped_modules'])} skipped modules\n"
    )
    for module, reason in data["skipped_modules"].items():
        sys.stdout.write(f"- {module}: {reason}\n")
    if data["wheel"]:
        sys.stdout.write(f"Wheel and dependency manifest: {data['wheel']}\n")
    (directory / "durations.json").write_text(json.dumps(durations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "run", "merge"))
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "number", type=int, nargs="?", help="Maximum shard count or shard index"
    )
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "merge":
        _merge(args.directory)
    else:
        if args.number is None or args.number < 1:
            parser.error("provide a positive shard count or index")
        plugin = _Partition(
            args.directory.resolve(), args.number, collect=args.mode == "collect"
        )
        raise SystemExit(plugin.run(args.pytest_args))
