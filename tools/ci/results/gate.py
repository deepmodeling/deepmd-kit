# SPDX-License-Identifier: LGPL-3.0-or-later
"""Join job outcomes and artifact-specific test evidence from one workflow attempt."""

import argparse
import json
import os
import subprocess
import sys
from collections import (
    Counter,
)
from pathlib import (
    Path,
)

from tools.ci.results.receipts import (
    check_consumers,
    read_receipts,
)
from tools.ci.scheduling.balance import (
    record_timings,
)
from tools.ci.scheduling.plan import (
    WINDOWS_CASES,
)
from tools.ci.testing.verify_suite import (
    digest,
    verify_suite,
)
from tools.release.check_batch import (
    check_files,
    release_files,
    sha256,
)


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
    args = parser.parse_args()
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
    if any(status not in {"success", "skipped"} for status in outcomes.values()):
        raise ValueError(f"Unsuccessful upstream jobs: {outcomes}")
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
    receipts = read_receipts(evidence, artifacts, plan)
    summaries = verify_run(plan, artifacts, assignments, reports, outcomes)
    check_consumers(plan, artifacts, receipts, assignments)
    jobs = []
    if Path("jobs.json").is_file():
        jobs = [
            job
            for page in json.loads(Path("jobs.json").read_bytes())
            for job in page["jobs"]
        ]
    timings = record_timings(plan, jobs, artifacts, assignments, reports)
    gpus = {"cpu": 0, "nccl": 2, "kokkos": 2, "mpi_cuda": 4, "gpu": 1}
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
            resource = history["environment"]["resource"]
            measured = history.get("occupied", summary["worker_seconds"])
            reserved = gpus[resource] * measured
            stream.write(
                f"- {target} {summary['suite']} · {summary['passed']} passed · "
                f"slowest {summary['longest_seconds']:.1f} s · "
                f"median {summary['median_seconds']:.1f} s · "
                f"workers {summary['worker_seconds']:.1f} s · "
                f"setup {summary['setup_seconds']:.1f} s · "
                f"queue {queue} · {resource} · "
                f"{reserved:.1f} GPU-seconds during measured work\n"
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
