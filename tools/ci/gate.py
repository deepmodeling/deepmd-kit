# SPDX-License-Identifier: LGPL-3.0-or-later
"""Join job outcomes and artifact-specific test evidence from one workflow attempt."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import (
    Counter,
)
from pathlib import (
    Path,
)

from tools.ci.loader import (
    required_clients,
)
from tools.ci.plan import (
    WINDOWS_CASES,
    program_groups,
)
from tools.ci.programs import (
    manifest,
)
from tools.ci.release import (
    check_files,
    release_files,
    sha256,
)
from tools.ci.scheduling.balance import (
    record_timings,
)
from tools.ci.verify import (
    digest,
    verify_suite,
)

_PLATFORMS = {
    "install-ubuntu-22.04": ("linux", "x86_64"),
    "install-windows-2022": ("win32", "amd64"),
    "install-macos-15": ("darwin", "arm64"),
    "source-arm64": ("linux", "aarch64"),
}


def _source_distribution(target: str, name: str) -> bool:
    return target == "portable" and name in ("sdk", "source-arm64")


def _check_jobs(plan: dict, results: dict[str, str]) -> None:
    expected = {
        name: "success" if selected else "skipped"
        for name, selected in {"plan": True, **plan["checks"]}.items()
    }
    for name, status in expected.items():
        if results.get(name) != status:
            raise ValueError(f"{name}: expected {status}, got {results.get(name)}")
    if unknown := results.keys() - expected.keys():
        raise ValueError(f"Unexpected jobs: {sorted(unknown)}")


def verify_run(
    plan: dict,
    artifacts: dict[str, dict],
    assignments: list[dict],
    reports: list[dict],
    job_results: dict[str, str],
) -> list[dict]:
    """Reject missing or repeated test suites, including omitted matrix members."""
    _check_jobs(plan, job_results)
    targets = plan["targets"]
    expected = set(targets)
    if plan["checks"]["build_sdist"]:
        expected.add("sdist")
    if plan["release"] and expected - set(plan["development"]) != {
        "sdist",
        "portable",
        "cu126",
        "cu130",
    }:
        raise ValueError("A release needs the source distribution and all three wheels")
    if artifacts.keys() != expected:
        raise ValueError(
            f"Expected artifacts {sorted(expected)}, got {sorted(artifacts)}"
        )

    suites = {
        (name, suite) for name, target in targets.items() for suite in target["suites"]
    }
    collected = Counter((item["target"], item["suite"]) for item in assignments)
    if collected != Counter(suites):
        raise ValueError(
            f"Expected one collection per suite {sorted(suites)}, got {collected}"
        )
    related = {key: [] for key in suites}
    for report in reports:
        key = (report["target"], report["suite"])
        if key not in suites:
            raise ValueError(f"Unexpected suite {key}")
        related[key].append(report)
    summaries = [
        verify_suite(
            plan,
            artifacts[item["target"]],
            item,
            related[item["target"], item["suite"]],
        )
        for item in assignments
    ]
    if "windows-2022" in targets.get("portable", {}).get("install", []):
        windows = {
            node
            for assignment in assignments
            for entries in assignment["discovered"].values()
            for node, markers in entries
            if "windows_ci" in markers
        }
        if windows != set(WINDOWS_CASES):
            raise ValueError(
                f"Windows selection differs from {WINDOWS_CASES}: {windows}"
            )
    if "cu126" in targets or "cu130" in targets:
        # A marker can exclude a case from every individual suite even when
        # each worker reports its own filtered selection correctly.
        discovered = {
            node
            for assignment in assignments
            for entries in assignment["discovered"].values()
            for node, _ in entries
            if node not in WINDOWS_CASES
        }
        completed = {node for report in reports for node in report["selected"]}
        if missing := discovered - completed:
            raise ValueError(f"No selected target executed {min(missing)}")
    return summaries


def _sdk_identity() -> dict[str, str]:
    """Check both the linked image and the complete installed SDK contents."""
    sdk = Path("sdk")
    native = json.loads((sdk / "share/deepmd/native.json").read_bytes())
    files = {
        path.relative_to(sdk).as_posix(): sha256(path)
        for path in sdk.rglob("*")
        if path.is_file()
    }
    return {
        "library": files["lib/libdeepmd.so"],
        "build_id": native["build_id"],
        "sdk": digest(files),
    }


def record_consumer(plan: dict, name: str) -> None:
    """Bind successful independent installation and host jobs to their inputs."""
    target = os.environ["TARGET"]
    if name not in plan["targets"][target]["consumers"]:
        raise ValueError(f"Unplanned consumer {target}/{name}")
    path = Path("evidence")
    path.mkdir(exist_ok=True)
    # The standalone SDK starts from the sdist in parallel with the portable
    # wheel. An NVIDIA SDK and its wheel come from the same native build.
    root = Path("source" if _source_distribution(target, name) else "dist")
    candidate = json.loads((root / "artifact.json").read_bytes())
    record = {
        "consumer": name,
        "target": target,
        "plan": digest(plan),
        "sha256": sha256(root / candidate["filename"]),
    }
    if name == "sdk" or name in plan["targets"][target]["clients"]:
        record.update(_sdk_identity())
        if name != "sdk":
            record["loaded"] = json.loads((path / "loaded.json").read_bytes())
    if name == "water":
        record["checkpoint"] = sha256(Path("water/model.ckpt-2.pt"))
        record["program"] = sha256(Path("water/model.pt2"))
    if name == "install-ubuntu-22.04":
        record["checkpoint"] = sha256(path / "model.ckpt-2.pt")
    if name.startswith("freeze-"):
        group = name.removeprefix("freeze-")
        record["models"] = sha256(Path("models", f"{group}.sha256"))
    elif groups := program_groups(name, target):
        record["models"] = {
            group: sha256(Path("models", f"{group}.sha256")) for group in groups
        }
    if name in _PLATFORMS:
        label = "source" if name == "source-arm64" else "default"
        record["runtime"] = json.loads((path / f"{label}.json").read_bytes())
    if name.startswith("install-"):
        if target != "portable":
            record["torch"] = (path / "torch.txt").read_text()
        record["dependencies"] = sha256(path / "requirements.txt")
    (path / "receipt.json").write_text(json.dumps(record))


def _verify_mpi(plan: dict, artifact: dict, directory: Path) -> None:
    """Require one successful selection and execution on every rank."""
    ranks = [directory / f"rank-{rank}" for rank in range(1, 4)]
    if set(directory.glob("rank-*")) != set(ranks):
        raise ValueError("Expected MPI ranks 0 to 3")
    selections = set()
    collections = set()
    for rank in (directory, *ranks):
        assignment = json.loads((rank / "assignment.json").read_bytes())
        (path,) = rank.glob("report-*.json")
        report = json.loads(path.read_bytes())
        if assignment["suite"] != "mpi":
            raise ValueError(f"{rank}: missing MPI suite")
        verify_suite(plan, artifact, assignment, [report])
        selections.add(tuple(report["selected"]))
        collections.add(assignment["collection"])
    if len(selections) != 1 or len(collections) != 4:
        raise ValueError("MPI ranks have different selections or duplicate reports")


def _read_receipts(directory: Path, artifacts: dict, plan: dict) -> list[dict]:
    receipts = []
    owners = set()
    for path in sorted(directory.glob("*/receipt.json")):
        receipt = json.loads(path.read_bytes())
        target = receipt["target"]
        if receipt["consumer"].startswith("freeze-"):
            files = json.loads(path.with_name("programs.json").read_bytes())["files"]
            if (
                not files
                or hashlib.sha256(manifest(files)).hexdigest() != receipt["models"]
            ):
                raise ValueError(f"{target}: incorrect deployment file manifest")
            for name in files:
                if (target, name) in owners:
                    raise ValueError(f"{target}: duplicate producer for {name}")
                owners.add((target, name))
        if receipt["consumer"] == "mpi":
            _verify_mpi(plan, artifacts[target], path.parent)
        if receipt["consumer"].startswith("install-"):
            requirements = path.with_name("requirements.txt")
            if sha256(requirements) != receipt["dependencies"]:
                raise ValueError(f"{target}: changed installation requirements")
            lines = requirements.read_text().splitlines()
            runtime = receipt.get("runtime")
            if not runtime or runtime != json.loads(
                path.with_name("offline.json").read_bytes()
            ):
                raise ValueError(f"{target}: default and offline environments differ")
            torch = f"torch=={runtime['torch']} --hash=sha256:"
            if not any(line.startswith(torch) for line in lines):
                raise ValueError(f"{target}: unexpected installed Torch version")
            record = artifacts[target]
            required = (
                f"deepmd-kit=={record['version']} --hash=sha256:{record['sha256']}"
            )
            if lines.count(required) != 1:
                raise ValueError(
                    f"{target}: offline installation used a different wheel"
                )
            if target != "portable":
                checksum = receipt["torch"].partition("#sha256=")[2]
                torch = f"torch=={record['native']['torch_version']} --hash=sha256:{checksum}"
                if lines.count(torch) != 1:
                    raise ValueError(f"{target}: unexpected PyTorch wheel")
        receipts.append(receipt)
    return receipts


def _check_consumers(
    plan: dict, artifacts: dict, receipts: list[dict], assignments: list[dict]
) -> None:
    expected = {
        (target, consumer)
        for target, spec in plan["targets"].items()
        for consumer in spec["consumers"]
    }
    if Counter((r["target"], r["consumer"]) for r in receipts) != Counter(expected):
        raise ValueError(
            f"Missing or duplicate consumer evidence, expected {sorted(expected)}"
        )
    index = {(r["target"], r["consumer"]): r for r in receipts}
    for assignment in assignments:
        target = assignment["target"]
        if "cuda" not in plan["targets"][target].get("build", {}):
            continue
        install = index[target, "install-ubuntu-22.04"]
        version = artifacts[target]["native"]["torch_version"]
        checksum = install["torch"].partition("#sha256=")[2]
        environment = assignment["environment"]
        if (
            environment["dependencies"].get("torch") != version
            or environment["dependency_hashes"].get("torch") != checksum
        ):
            raise ValueError(
                f"{target}/{assignment['suite']}: PyTorch differs from the installed distribution"
            )
    for (target, name), receipt in index.items():
        source = "sdist" if _source_distribution(target, name) else target
        if (
            receipt["plan"] != digest(plan)
            or receipt["sha256"] != artifacts[source]["sha256"]
        ):
            raise ValueError(f"{target}/{name}: different plan or distribution")
        if name in _PLATFORMS:
            runtime = receipt.get("runtime", {})
            actual = (runtime.get("system"), runtime.get("machine"))
            if (
                actual != _PLATFORMS[name]
                or runtime.get("version") != artifacts[source]["version"]
            ):
                raise ValueError(
                    f"{target}/{name}: incorrect installed environment {runtime}"
                )
        if name == "sdk" and target != "portable":
            if receipt["build_id"] != artifacts[target]["native"]["build_id"]:
                raise ValueError(f"{target}: SDK differs from the wheel build")
        if name in plan["targets"][target]["clients"]:
            sdk = index[target, "sdk"]
            if any(receipt[key] != sdk[key] for key in ("sdk", "library", "build_id")):
                raise ValueError(f"{target}/{name}: different installed SDK")
            loaded = receipt["loaded"]
            missing = required_clients(name, target) - Counter(loaded["clients"])
            if missing or loaded["sha256"] != sdk["library"]:
                raise ValueError(f"{target}/{name}: wrong SDK library loaded")
            if name == "water":
                if not re.fullmatch("[0-9a-f]{64}", receipt.get("program") or ""):
                    raise ValueError(f"{target}: missing water program digest")
                if (
                    receipt["checkpoint"]
                    != index[target, "install-ubuntu-22.04"]["checkpoint"]
                ):
                    raise ValueError(
                        f"{target}: water checkpoint differs from the installed example"
                    )
            if groups := program_groups(name, target):
                expected_models = {
                    group: index[target, f"freeze-{group}"]["models"]
                    for group in groups
                }
                if receipt["models"] != expected_models:
                    raise ValueError(f"{target}/{name}: different deployed models")


def _read_all(directory: Path, pattern: str) -> list[dict]:
    return [
        json.loads(path.read_bytes()) for path in sorted(directory.glob(f"*/{pattern}"))
    ]


def incomplete(plan: dict, assignments: list[dict], reports: list[dict]) -> list[str]:
    """Identify work that cannot be credited, including absent matrix members."""
    remaining = {
        (target, suite)
        for target, spec in plan["targets"].items()
        for suite in spec["suites"]
    }
    details = []
    observed = set()
    for report in reports:
        key = report["target"], report["suite"], report["shard"]
        observed.add(key)
        prefix = "/".join(map(str, key))
        if report["exitstatus"]:
            details.append(f"{prefix} exited with {report['exitstatus']}")
        for phase in report["phases"]:
            if phase["outcome"] != "passed":
                details.append(
                    f"{prefix} {phase['phase']} {phase['outcome']} {phase['nodeid']}"
                )
    for assignment in assignments:
        target, suite = assignment["target"], assignment["suite"]
        remaining.discard((target, suite))
        for shard in range(1, len(assignment["shards"]) + 1):
            if (target, suite, shard) not in observed:
                details.append(f"{target}/{suite}/{shard} missing report")
    details.extend(
        f"{name}/{suite} missing collection" for name, suite in sorted(remaining)
    )
    return details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("plan.json"))
    parser.add_argument("--record")
    args = parser.parse_args()
    if args.record:
        record_consumer(json.loads(args.plan.read_bytes()), args.record)
        return
    outcomes = {
        key: value["result"] for key, value in json.loads(os.environ["RESULTS"]).items()
    }
    sys.stdout.write(f"Workflow results: {outcomes}\n")
    summary_path = Path(os.environ["GITHUB_STEP_SUMMARY"])
    with summary_path.open("a") as stream:
        for name, outcome in outcomes.items():
            stream.write(f"- {name} · {outcome}\n")
    if outcomes["plan"] != "success":
        raise ValueError(f"Planning did not succeed: {outcomes['plan']}")
    plan = json.loads(args.plan.read_bytes())
    revision, tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD", "HEAD^{tree}"], text=True
    ).splitlines()
    batch = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    if (
        digest(plan) != os.environ["PLAN_DIGEST"]
        or revision != plan["revision"]
        or tree != plan["tree"]
        or batch != f"{plan['run_id']}-{plan['attempt']}"
    ):
        raise ValueError("The plan, revision or workflow attempt changed")
    evidence = Path("evidence")
    assignments = _read_all(evidence, "assignment.json")
    reports = _read_all(evidence, "report-*.json")
    with summary_path.open("a") as stream:
        for detail in incomplete(plan, assignments, reports):
            stream.write(f"- `{detail}`\n")
    _check_jobs(plan, outcomes)
    artifacts = {}
    if plan["checks"]["build_sdist"]:
        artifacts = check_files(
            Path("packages"),
            batch,
            plan["version"],
            revision,
            {"sdist", *plan["targets"]} - set(plan["development"]),
        )
    distributions = release_files(artifacts)
    for target in plan["development"]:
        directory = Path("builds", f"build-{batch}-{target}")
        record = json.loads((directory / "artifact.json").read_bytes())
        (wheel,) = directory.glob("*.whl")
        if (
            record["target"] != target
            or record["revision"] != revision
            or record["filename"] != wheel.name
            or record["sha256"] != sha256(wheel)
        ):
            raise ValueError(f"Unexpected development build for {target}")
        artifacts[target] = record
    receipts = _read_receipts(evidence, artifacts, plan)
    summaries = verify_run(plan, artifacts, assignments, reports, outcomes)
    _check_consumers(plan, artifacts, receipts, assignments)
    jobs = []
    if Path("jobs.json").is_file():
        jobs = [
            job
            for page in json.loads(Path("jobs.json").read_bytes())
            for job in page["jobs"]
        ]
    timings = record_timings(plan, jobs, artifacts, assignments, reports)
    with summary_path.open("a") as stream:
        stream.write(f"Candidate {revision} · {plan['reason']}\n\n")
        for summary in summaries:
            history = summary.pop("history")
            target = summary["target"]
            if summary["suite"] == "scientific" and timings:
                history.update(timings[target])
                path = Path("history") / target
                path.mkdir(parents=True, exist_ok=True)
                (path / "history.json").write_text(json.dumps(history))
            queue = f"{history['queue']} s" if "queue" in history else "unavailable"
            stream.write(
                f"- {target} {summary['suite']} · {summary['passed']} passed · "
                f"slowest {summary['longest_seconds']:.1f} s · "
                f"median {summary['median_seconds']:.1f} s · "
                f"workers {summary['worker_seconds']:.1f} s · "
                f"setup {summary['setup_seconds']:.1f} s · "
                f"queue {queue}\n"
            )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        stream.write(f"timings={json.dumps(bool(timings))}\n")
    if plan["release"]:
        approval = {
            "batch": batch,
            "revision": revision,
            "files": distributions,
            "torch": {
                item["target"]: item["torch"] for item in receipts if "torch" in item
            },
        }
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
            stream.write(f"approval={json.dumps(approval)}\n")


if __name__ == "__main__":
    main()
