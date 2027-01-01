# SPDX-License-Identifier: LGPL-3.0-or-later
"""Collect pytest suites and schedule whole files on comparable workers."""

from __future__ import (
    annotations,
)

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import (
    Counter,
)
from contextlib import (
    chdir,
)
from dataclasses import (
    dataclass,
    field,
)
from importlib import (
    metadata,
)
from importlib.util import (
    find_spec,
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
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    TYPE_CHECKING,
)
from uuid import (
    uuid4,
)
from zipfile import (
    ZipFile,
)

import pytest
from packaging.utils import (
    canonicalize_name,
)

from tools.ci.verify import (
    digest,
    suite_identity,
    verify_assignment,
    verify_collection,
    verify_report,
)

if TYPE_CHECKING:
    from collections.abc import (
        Generator,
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


def assign_shards(
    collected: dict[str, list[str]], timings: Timings, capacity: Capacity
) -> list[list[str]]:
    """Return complete node IDs per shard in their original collection order.

    Keep files together to share fixtures. Compare longest-first assignments
    against the unsplit suite, charging queue time to the critical path only.
    The smallest allocation within measured variation of the fastest schedule
    avoids extra worker setup when another branch limits completion.
    """
    nodes = list(chain.from_iterable(collected.values()))
    if not nodes or len(nodes) != len(set(nodes)) or not all(collected.values()):
        raise ValueError("expected nonempty files and unique collected test IDs")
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
    if not known or capacity.slots == 1:
        return [nodes]

    estimate = median(known)
    work = {
        path: timings.files.get(path, 0)
        + math.fsum(timings.seconds.get(node, estimate) for node in ids)
        for path, ids in collected.items()
    }
    order = sorted(work, key=lambda path: (-work[path], path))
    candidates = []
    for count in range(1, min(len(work), capacity.slots) + 1):
        finish = delays[:count]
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
        candidates.append((max(elapsed, capacity.critical_path), owners))

    limit = min(elapsed for elapsed, _ in candidates) + timings.variation
    owners = next(allocation for elapsed, allocation in candidates if elapsed <= limit)
    shards: list[list[str]] = [[] for _ in set(owners.values())]
    for path, ids in collected.items():
        shards[owners[path]].extend(ids)
    return shards


@dataclass(eq=False)
class _Recorder:
    """Retain the independent selection and all phase reports without deduplication."""

    suite: dict
    expected: dict[str, list[str]] | None
    discovered: dict[str, list[tuple[str, list[str]]]] = field(default_factory=dict)
    collected: dict[str, list[str]] = field(default_factory=dict)
    selected: list[str] = field(default_factory=list)
    phases: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    collected_at: float = 0

    def pytest_itemcollected(self, item: pytest.Item) -> None:
        path = item.path.relative_to(item.config.rootpath).as_posix()
        markers = sorted({mark.name for mark in item.iter_markers()})
        self.discovered.setdefault(path, []).append((item.nodeid, markers))

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped.append(f"{report.nodeid}: {report.longrepr}")

    @pytest.hookimpl(wrapper=True)
    def pytest_collection(
        self, session: pytest.Session
    ) -> Generator[None, object, object]:
        # The finish hook also runs during exception unwinding. Verify the
        # selection only after the entire collection hook returns normally.
        result = yield
        if session.testsfailed:
            return result
        if self.skipped:
            raise pytest.UsageError(f"skipped during collection: {self.skipped[0]}")
        files = self.suite["paths"] if self.expected is None else self.expected
        if missing := set(files) - self.discovered.keys():
            raise pytest.UsageError(f"no tests discovered for {min(missing)}")
        for item in session.items:
            path = item.path.relative_to(session.config.rootpath).as_posix()
            self.collected.setdefault(path, []).append(item.nodeid)
            self.selected.append(item.nodeid)
        try:
            verify_collection(self.suite, self.discovered, self.collected)
        except ValueError as error:
            raise pytest.UsageError(str(error)) from error
        if self.expected is not None and Counter(self.selected) != Counter(
            chain.from_iterable(self.expected.values())
        ):
            raise pytest.UsageError(
                "test selection differs from independent collection"
            )
        self.collected_at = time.perf_counter()
        return result

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        # Successful subtests contribute to the enclosing call's duration.
        if isinstance(report, pytest.SubtestReport) and report.passed:
            return
        outcome = report.outcome
        if hasattr(report, "wasxfail"):
            outcome = "xpass" if report.passed else "xfail"
        self.phases.append(
            {
                "nodeid": report.nodeid,
                "phase": report.when,
                "outcome": outcome,
                "seconds": report.duration,
            }
        )


def _check_installation(wheel: Path) -> str:
    """Match import origins and installed package bytes to the checked wheel."""
    distribution = metadata.distribution("deepmd-kit")
    for package in ("deepmd", "dpa_adapt"):
        spec = find_spec(package)
        expected = distribution.locate_file(f"{package}/__init__.py")
        if spec is None or spec.origin is None or Path(spec.origin) != expected:
            raise ValueError(f"expected {package} to load from {expected}, got {spec}")

    with ZipFile(wheel) as archive:
        (record,) = [p for p in archive.namelist() if p.endswith(".dist-info/RECORD")]
        entries = archive.read(record).decode()
    for name, checksum, _ in csv.reader(io.StringIO(entries)):
        if not name.startswith(("deepmd/", "dpa_adapt/")):
            continue
        with distribution.locate_file(name).open("rb") as stream:
            content = hashlib.file_digest(stream, "sha256").digest()
        actual = base64.urlsafe_b64encode(content).decode().rstrip("=")
        if checksum != f"sha256={actual}":
            raise ValueError(f"installed {name} differs from {wheel.name}")
    with wheel.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dependency_hashes(report: Path, wheel_hash: str) -> dict[str, str]:
    """Bind the installed versions to pip's download records without retaining URLs."""
    hashes = {}
    for entry in json.loads(report.read_bytes())["install"]:
        name = canonicalize_name(entry["metadata"]["name"])
        version = entry["metadata"]["version"]
        if metadata.version(name) != version:
            raise ValueError(f"expected the recorded installation of {name} {version}")
        hashes[name] = entry["download_info"]["archive_info"]["hashes"]["sha256"]
    if hashes.pop("deepmd-kit", None) != wheel_hash:
        raise ValueError(f"{report}: pip did not install the specified wheel")
    return hashes


def _environment(resource: str, hashes: dict[str, str]) -> dict:
    device = "cpu" if resource == "cpu" else "cuda"
    if os.environ.get("DEVICE") != device:
        raise ValueError(f"{resource} requires DEVICE={device}")
    hardware = platform.processor() or platform.machine()
    if device == "cuda":
        import torch

        devices = 2 if resource in {"kokkos", "nccl"} else 1
        available = torch.cuda.device_count()
        if available < devices:
            raise ValueError(f"{resource} needs {devices} GPUs, found {available}")
        hardware = torch.cuda.get_device_name()
    # Enumeration includes shadowed installations. Resolve each distribution
    # by name with the same search order used for the installation report.
    names = {canonicalize_name(dist.name) for dist in metadata.distributions()}
    return {
        "platform": sys.platform,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "resource": resource,
        "hardware": hardware,
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "dependency_hashes": hashes,
        "dependencies": {
            name: metadata.version(name) for name in sorted(names - {"deepmd-kit"})
        },
    }


def _schedule(
    history: Path | None, slots: int, identity: dict
) -> tuple[Timings, Capacity]:
    """Only pay for independent collection if previous work predicts a gain."""
    if slots < 1:
        raise ValueError("at least one available slot is required")
    if history is None or not history.is_file():
        return Timings({}), Capacity(1)
    sample = json.loads(history.read_bytes())
    if any(sample[k] != identity[k] for k in ("target", "suite", "environment")):
        return Timings({}), Capacity(1)
    timings = Timings(**sample["timings"])
    queue = sorted(sample.get("queue", ()))[:slots]
    if queue and len(queue) < slots:
        queue.extend([median(queue)] * (slots - len(queue)))
    capacity = Capacity(slots, tuple(queue), sample.get("critical_path", 0))
    if len(assign_shards(sample["collected"], timings, capacity)) == 1:
        capacity = Capacity(1)
    return timings, capacity


def _execute(
    root: Path,
    paths: list[str],
    recorder: _Recorder,
    junit: Path | None,
    plugins: tuple[object, ...] = (),
) -> int:
    if os.environ.get("PYTEST_ADDOPTS") or os.environ.get("PYTEST_PLUGINS"):
        raise ValueError("CI pytest selection and plugins must come from the plan")
    include = recorder.suite.get("include_markers", ())
    exclude = recorder.suite.get("exclude_markers", ())
    filters = []
    if include:
        filters.append(f"({' or '.join(include)})")
    if exclude:
        filters.append(f"not ({' or '.join(exclude)})")
    options = [
        "-q",
        "-rs",
        "--strict-markers",
        "-p",
        "pytest_timeout",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        f"--rootdir={root}",
        f"--confcutdir={root}",
        "-m",
        " and ".join(filters),
        "--collect-only" if junit is None else f"--junitxml={junit}",
    ]
    with TemporaryDirectory() as directory, chdir(directory):
        return pytest.main(
            [*options, *(str(root / path) for path in paths)],
            plugins=[recorder, *plugins],
        )


def run_suite(
    root: Path,
    plan: dict,
    artifact: dict,
    name: str,
    output: Path,
    *,
    assignment: dict | None = None,
    shard: int = 1,
    history: Path | None = None,
    slots: int = 1,
    setup_seconds: float = 0,
    plugins: tuple[object, ...] = (),
) -> int:
    """Run a checked installation against a planned suite or one assigned shard.

    With comparable history and available workers, the first job may perform
    only an independent collection. A subsequent job takes a one-based shard
    index and the exact assignment produced by that collection.
    """
    started = time.perf_counter() - setup_seconds
    suite = plan["targets"][artifact["target"]]["suites"][name]
    identity = suite_identity(plan, artifact, name)
    identity["environment"] = _environment(
        suite["resource"], artifact.get("dependency_hashes", {})
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "assignment.json").exists() or any(output.glob("report-*.json")):
        raise ValueError(f"{output}: use a fresh output directory for each job")

    # === Step 1. Resolve only the files needed by this worker. ===
    expected = None
    paths = suite["paths"]
    collect_only = False
    if assignment is not None:
        verify_assignment(plan, artifact, assignment)
        if any(assignment[k] != v for k, v in identity.items()):
            raise ValueError("shard environment differs from independent collection")
        if not 1 <= shard <= len(assignment["shards"]):
            raise ValueError(f"invalid shard {shard}")
        nodes = set(assignment["shards"][shard - 1])
        expected = {
            path: ids
            for path, ids in assignment["collected"].items()
            if nodes.intersection(ids)
        }
        paths = list(expected)
    else:
        timings, capacity = _schedule(history, slots, identity)
        collect_only = capacity.slots > 1

    # === Step 2. Fix the selection before any test can execute. ===
    recorder = _Recorder(suite, expected)
    junit = None if collect_only else output / f"report-{shard}.xml"
    status = _execute(root, paths, recorder, junit, plugins)
    elapsed = time.perf_counter() - started
    if not recorder.collected_at or not recorder.selected:
        return status or pytest.ExitCode.NO_TESTS_COLLECTED
    if assignment is None:
        if collect_only and status:
            return status
        shards = assign_shards(recorder.collected, timings, capacity)
        assignment = {
            **identity,
            "collection": uuid4().hex,
            "discovered": recorder.discovered,
            "collected": recorder.collected,
            "shards": shards,
            "previous_test_seconds": math.fsum(timings.seconds.values())
            if timings.seconds.keys() == set(recorder.selected)
            else None,
            "collection_seconds": recorder.collected_at - started,
            "independent_seconds": elapsed if collect_only else 0,
        }
        if not status:
            verify_assignment(plan, artifact, assignment)
        (output / "assignment.json").write_text(json.dumps(assignment))
        if destination := os.environ.get("GITHUB_OUTPUT"):
            matrix = list(range(1, len(shards) + 1)) if collect_only else []
            with Path(destination).open("a") as stream:
                stream.write(f"shards={json.dumps(matrix)}\n")
        if collect_only:
            return 0

    # === Step 3. Preserve unsuccessful phases and propagate pytest failures. ===
    report = {
        **identity,
        "assignment": digest(assignment),
        "shard": shard,
        "exitstatus": int(status),
        "selected": recorder.selected,
        "phases": recorder.phases,
        "elapsed": elapsed,
        "setup_seconds": setup_seconds,
    }
    (output / f"report-{shard}.json").write_text(json.dumps(report))
    if not status:
        verify_report(assignment, report)
    return status


def main(argv: list[str] | None = None, *, plugins: tuple[object, ...] = ()) -> int:
    """Test a suite directly or run one shard of an independent collection."""
    started = float(os.environ.get("CI_STARTED_AT") or time.time())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "run"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--install-report", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--assignment", type=Path)
    parser.add_argument("--shard", type=int, default=1)
    args = parser.parse_args(argv)
    if args.mode == "run" and args.assignment is None:
        parser.error("run requires --assignment")

    if args.mode == "test" and (args.assignment is not None or args.shard != 1):
        parser.error("only run accepts a shard assignment")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    root = Path(__file__).resolve().parents[2]
    plan = json.loads(args.plan.read_bytes())
    revision, tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD", "HEAD^{tree}"], cwd=root, text=True
    ).splitlines()
    if (revision, tree) != (plan["revision"], plan["tree"]):
        raise ValueError("checkout does not match the planned revision and tree")
    if os.environ.get("GITHUB_ACTIONS") == "true" and (
        os.environ["GITHUB_SHA"] != revision
        or os.environ["GITHUB_RUN_ID"] != plan["run_id"]
        or os.environ["GITHUB_RUN_ATTEMPT"] != plan["attempt"]
    ):
        raise ValueError("test plan belongs to a different workflow attempt")
    artifact = {
        "target": args.target,
        "revision": revision,
        "filename": args.artifact.name,
        "sha256": _check_installation(args.artifact),
    }
    report = args.install_report
    if report is None and os.environ.get("GITHUB_ACTIONS") == "true":
        report = root / "build/install-report.json"
    if report is not None:
        artifact["dependency_hashes"] = _dependency_hashes(report, artifact["sha256"])
    return run_suite(
        root,
        plan,
        artifact,
        args.suite,
        args.output,
        assignment=json.loads(args.assignment.read_bytes())
        if args.assignment
        else None,
        shard=args.shard,
        history=args.history,
        slots=args.slots,
        setup_seconds=time.time() - started,
        plugins=plugins,
    )


if __name__ == "__main__":
    raise SystemExit(main())
