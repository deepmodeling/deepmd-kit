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
import shutil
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

from tools.ci.scheduling.balance import (
    Capacity,
    Timings,
    assign_shards,
    schedule,
)
from tools.ci.testing.verify_suite import (
    digest,
    job_identity,
    suite_identity,
    verify_assignment,
    verify_collection,
    verify_report,
)

if TYPE_CHECKING:
    from collections.abc import (
        Generator,
    )


def _shard_group(item: pytest.Item, path: str) -> str:
    """Keep a file intact unless a case declares an independent unit of work."""
    marker = item.get_closest_marker("shard_group")
    if marker is None:
        return path
    if not marker.args and not marker.kwargs:
        return item.nodeid
    if marker.kwargs or len(marker.args) != 1:
        raise pytest.UsageError(
            f"{item.nodeid}: expected shard_group or shard_group(name)"
        )
    (name,) = marker.args
    if not isinstance(name, str) or not name or ":" in name:
        raise pytest.UsageError(f"{item.nodeid}: invalid shard group {name!r}")
    # A single colon distinguishes named groups from pytest's full node IDs.
    return f"{path}:{name}"


@dataclass(eq=False)
class _Recorder:
    """Retain the independent selection and all phase reports without deduplication."""

    suite: dict
    expected: dict[str, list[str]] | None
    timings: Timings
    capacity: Capacity
    assigned: set[str] | None = None
    groups: dict[str, list[str]] = field(default_factory=dict)
    shards: list[list[str]] = field(default_factory=list)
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

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        if self.suite.get("exact"):
            required = set(self.suite["required"])
            excluded = [item for item in items if item.nodeid not in required]
            config.hook.pytest_deselected(items=excluded)
            items[:] = [item for item in items if item.nodeid in required]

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
            group = _shard_group(item, path)
            self.groups.setdefault(group, []).append(item.nodeid)
        try:
            verify_collection(self.suite, self.discovered, self.collected)
        except ValueError as error:
            raise pytest.UsageError(str(error)) from error
        if self.expected is not None and Counter(
            chain.from_iterable(self.collected.values())
        ) != Counter(chain.from_iterable(self.expected.values())):
            raise pytest.UsageError(
                "test selection differs from independent collection"
            )
        # Verify the full file selection before restricting execution to this
        # worker. A changed case in a sibling group must invalidate the run.
        if self.assigned is not None:
            for ids in self.groups.values():
                assigned = self.assigned.intersection(ids)
                if assigned and len(assigned) != len(ids):
                    raise pytest.UsageError(
                        f"assignment splits a fixture group: {ids[0]}"
                    )
            selected, excluded = [], []
            for item in session.items:
                if item.nodeid in self.assigned:
                    selected.append(item)
                else:
                    excluded.append(item)
            session.config.hook.pytest_deselected(items=excluded)
            session.items[:] = selected
            session.testscollected = len(selected)
        self.selected = [item.nodeid for item in session.items]
        self.collected_at = time.perf_counter()
        if self.expected is None:
            self.shards = assign_shards(self.groups, self.timings, self.capacity)
        return result

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtestloop(self) -> bool | None:
        # Let pytest run this collection in place unless multiple workers
        # are still worthwhile after seeing the current file distribution.
        return True if len(self.shards) > 1 else None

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


def _tile_compiler(report: Path) -> dict[str, dict[str, str]]:
    """Verify the compiler prefix separately from the CUDA packages used by Torch."""
    prefix = Path(sys.prefix)
    installed = {
        canonicalize_name(dist.name): dist.version
        for dist in metadata.distributions(path=[str(prefix / "cutile")])
    }
    records = {}
    for entry in json.loads(report.read_bytes())["install"]:
        name = canonicalize_name(entry["metadata"]["name"])
        records[name] = {
            "version": entry["metadata"]["version"],
            "sha256": entry["download_info"]["archive_info"]["hashes"]["sha256"],
        }
    versions = {name: record["version"] for name, record in records.items()}
    if versions != installed or "nvidia-cuda-tileiras" not in installed:
        raise ValueError(f"{report}: compiler packages differ from the installation")
    if shutil.which("tileiras") != str(prefix / "bin/tileiras"):
        raise ValueError(f"Expected the cuTile compiler launcher under {prefix}")
    return records


def _environment(resource: str, hashes: dict[str, str]) -> dict:
    device = "cpu" if resource == "cpu" else "cuda"
    if os.environ.get("DEVICE") != device:
        raise ValueError(f"{resource} requires DEVICE={device}")
    hardware = platform.processor() or platform.machine()
    if device == "cuda":
        import torch

        devices = {"kokkos": 2, "nccl": 2, "mpi_cuda": 4}.get(resource, 1)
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
        "cache": os.environ.get("CI_CACHE_STATE"),
        "dependency_hashes": hashes,
        "dependencies": {
            name: metadata.version(name) for name in sorted(names - {"deepmd-kit"})
        },
    }


def _execute(
    root: Path,
    paths: list[str],
    recorder: _Recorder,
    junit: Path,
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
        f"--junitxml={junit}",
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
    if "tile_compiler" in artifact:
        if "nvidia-cuda-tileiras" in identity["environment"]["dependencies"]:
            raise ValueError("cuTile compiler packages must be isolated from Torch")
        identity["environment"]["tile_compiler"] = artifact["tile_compiler"]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "assignment.json").exists() or any(output.glob("report-*.json")):
        raise ValueError(f"{output}: use a fresh output directory for each job")

    # === Step 1. Resolve only the files needed by this worker. ===
    expected = None
    nodes = None
    paths = suite["paths"]
    timings, capacity = Timings({}), Capacity(1)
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
        timings, capacity = schedule(history, slots, identity, plan)

    # === Step 2. Fix the selection before any test can execute. ===
    recorder = _Recorder(suite, expected, timings, capacity, assigned=nodes)
    junit = output / f"report-{shard}.xml"
    status = _execute(root, paths, recorder, junit, plugins)
    elapsed = time.perf_counter() - started
    if not recorder.collected_at or not recorder.selected:
        return status or pytest.ExitCode.NO_TESTS_COLLECTED
    if assignment is None:
        shards = recorder.shards
        collect_only = len(shards) > 1
        if collect_only:
            if status:
                return status
            junit.unlink()
        assignment = {
            **identity,
            "job": job_identity(),
            "collection": uuid4().hex,
            "discovered": recorder.discovered,
            "collected": recorder.collected,
            "groups": recorder.groups,
            "shards": shards,
            "previous_shard_seconds": [
                math.fsum(timings.seconds[node] for node in nodes) for nodes in shards
            ]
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
        "job": job_identity(),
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
    root = Path(__file__).resolve().parents[3]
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
        if args.target == "cuda-wide" and args.suite == "scientific":
            artifact["tile_compiler"] = _tile_compiler(
                report.with_name("cutile-report.json")
            )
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
