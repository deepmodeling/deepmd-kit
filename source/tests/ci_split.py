# SPDX-License-Identifier: LGPL-3.0-or-later
"""Balance CI shards by duration without repeating shared test setup.

Each class and each parametrized function form a unit. Units consuming the
same module-scoped fixture run together, including xUnit module setup.
"""

from __future__ import (
    annotations,
)

import hashlib
import heapq
import json
import math
from collections import (
    defaultdict,
)
from dataclasses import (
    dataclass,
    field,
)
from pathlib import (
    Path,
)

import pytest

_ASSIGNMENT = pytest.StashKey[str]()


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
    groups = [_TestGroup() for _ in range(splits)]
    heap = [(0.0, 0, index) for index in range(splits)]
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


def _assignment_digest(groups: list[_TestGroup]) -> str:
    """Identify the full partition independently of collection order and timings."""
    assignment = [sorted(item.nodeid for item in group.items) for group in groups]
    return hashlib.sha256(json.dumps(assignment).encode()).hexdigest()


def _load_durations(path: Path) -> dict[str, float]:
    """Load pytest-split's duration cache, including its legacy list format."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        raise pytest.UsageError(f"cannot read duration cache {path}: {exc}") from exc

    if isinstance(data, list):
        try:
            data = dict(data)
        except (TypeError, ValueError) as exc:
            raise pytest.UsageError(
                f"duration cache {path} contains an invalid legacy list"
            ) from exc
    if isinstance(data, dict) and isinstance(data.get("durations"), dict):
        data = data["durations"]
    if not isinstance(data, dict):
        raise pytest.UsageError(f"duration cache {path} must contain a JSON object")
    try:
        return {str(nodeid): float(duration) for nodeid, duration in data.items()}
    except (TypeError, ValueError) as exc:
        raise pytest.UsageError(
            f"duration cache {path} contains a non-numeric duration"
        ) from exc


def pytest_addoption(parser: pytest.Parser) -> None:
    """Declare CI-specific split options without activating pytest-split."""
    group = parser.getgroup("DeePMD grouped CI splitting")
    group.addoption(
        "--ci-splits",
        type=int,
        help="Number of grouped CI test shards.",
    )
    group.addoption(
        "--ci-group",
        type=int,
        help="One-based grouped CI shard to execute.",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> int | None:
    """Validate grouped split options before pytest starts collection."""
    splits = config.getoption("ci_splits")
    group = config.getoption("ci_group")
    if splits is None and group is None:
        return None
    if splits is None or group is None:
        raise pytest.UsageError("--ci-splits and --ci-group must be used together")
    if splits < 1:
        raise pytest.UsageError("--ci-splits must be at least 1")
    if group < 1 or group > splits:
        raise pytest.UsageError("--ci-group must be between 1 and --ci-splits")
    return None


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Select one grouped shard after the complete test suite is collected."""
    splits = config.getoption("ci_splits")
    group_index = config.getoption("ci_group")
    if splits is None or group_index is None:
        return

    durations_path = Path(config.getoption("durations_path"))
    durations = _load_durations(durations_path)
    groups = _split_items(items, durations, splits)
    if config.getoption("store_durations") and config.getoption("clean_durations"):
        config.stash[_ASSIGNMENT] = _assignment_digest(groups)

    selected = groups[group_index - 1]
    selected_ids = {item.nodeid for item in selected.items}
    deselected = [item for item in items if item.nodeid not in selected_ids]
    items[:] = selected.items
    config.hook.pytest_deselected(items=deselected)

    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        estimate_source = "runtime cache" if durations else "test-count fallback"
        reporter.write_line(
            "[deepmd-ci-split] "
            f"group {group_index}/{splits}: {len(selected.items)} tests in "
            f"{selected.unit_count} units, estimated "
            f"{selected.estimated_duration:.2f}s ({estimate_source})"
        )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Include the partition digest after pytest-split writes the shard timings."""
    config = session.config
    if exitstatus != pytest.ExitCode.OK or _ASSIGNMENT not in config.stash:
        return

    path = Path(config.getoption("durations_path"))
    report = {
        "assignment": config.stash[_ASSIGNMENT],
        "durations": json.loads(path.read_text(encoding="utf-8")),
    }
    path.write_text(json.dumps(report), encoding="utf-8")
