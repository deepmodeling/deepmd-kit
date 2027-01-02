# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select consumers of a single source snapshot before collecting tests."""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from collections.abc import (
    Mapping,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

from tools.ci.clients.programs import (
    API_GROUPS,
)
from tools.ci.scheduling.suites import (
    select_suites,
)
from tools.ci.testing.verify_suite import (
    digest,
)

REPOSITORY = "deepmodeling/deepmd-kit"
WINDOWS_CASES = (
    "tests/python/data/sources/test_lmdb_merge.py::TestMergeDestination::test_merge_preserves_junction_chain",
)
_DISTRIBUTIONS = {"portable", "cu126", "cu130"}
_DOC_EXTENSIONS = (".md", ".rst", ".png", ".jpg", ".jpeg", ".svg", ".webp")


def changed_paths(base: str, revision: str) -> list[str] | None:
    """Return both sides of renames. Unknown ancestry or modes require all checks."""
    if not base:
        return None
    try:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", base, revision], check=True
        )
        diff = subprocess.check_output(
            ["git", "diff", "--raw", "-z", "--no-renames", base, revision, "--"]
        )
    except subprocess.CalledProcessError:
        return None
    if not diff.endswith(b"\0"):
        return None
    entries = diff[:-1].split(b"\0")
    paths = []
    for header, path in zip(entries[::2], entries[1::2], strict=True):
        old, new, _, _, status = header.split()
        if (
            old not in (b":000000", b":100644")
            or new not in (b"000000", b"100644")
            or status not in (b"A", b"D", b"M")
        ):
            return None
        paths.append(os.fsdecode(path))
    return paths


def _lammps_groups(target: str) -> tuple[str, ...]:
    if target == "portable":
        return ("lammps-domain", "lammps-lattice", "lammps-long-range", "lammps")
    return ("lammps",)


def program_groups(client: str, target: str) -> tuple[str, ...]:
    """Return the disjoint deployment artifacts consumed by one installed client."""
    if client == "lammps":
        shared = ("domain", "trained", *API_GROUPS) if target == "portable" else ()
        return (*_lammps_groups(target), *shared)
    return {
        "c": ("trained",),
        "ipi": ("trained",),
        "mpi-client": ("domain",),
        "cpu-api": tuple(API_GROUPS),
    }.get(client, ())


def _runner_pools(config: Mapping[str, str]) -> dict[str, list[str]]:
    """Resolve device reservations independently of CUDA architecture labels."""
    pools = {"gpu": ["self-hosted", "gpu", "linux-x64"]}
    for resource, key, count in (
        ("nccl", "NCCL_RUNNERS", 2),
        ("mpi_cuda", "MPI_GPU_RUNNERS", 4),
    ):
        value = config.get(key)
        labels = (
            json.loads(value) if value else ["self-hosted", f"gpu-{count}", "linux-x64"]
        )
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(label, str) and label.strip() for label in labels)
        ):
            raise ValueError(f"{key} requires a nonempty JSON array of runner labels")
        pools[resource] = labels
    pools["kokkos"] = pools["nccl"]
    return pools


def select_checks(
    event: dict[str, str],
    changes: list[str] | None,
    targets: dict[str, dict[str, Any]],
    *,
    runners: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Decide the build and execution obligations, independently of runner capacity."""
    if set(targets) != _DISTRIBUTIONS:
        raise ValueError(
            f"Expected release targets {sorted(_DISTRIBUTIONS)}, got {sorted(targets)}"
        )
    release = event["name"] == "push" and event["ref"].startswith("refs/tags/v")
    explicit = event["name"] == "workflow_dispatch" or event.get("label") == "Test CUDA"
    docs_only = bool(changes) and all(
        path.startswith("doc/")
        and path.endswith(_DOC_EXTENSIONS)
        and not path.startswith("doc/install/")
        for path in changes or ()
    )
    code = release or explicit or not docs_only
    # A narrow exception applies only to changes with known, isolated consumers.
    isolated = bool(changes) and all(
        path.startswith(("src/python/dpa_adapt/", "tests/integration/dpa_adapt/"))
        for path in changes or ()
    )
    full = release or explicit or (code and not isolated)
    gpu = (
        full
        and event["repository"] == REPOSITORY
        and (release or explicit or event["name"] == "merge_group")
    )
    if release and not gpu:
        raise ValueError("A release needs both CUDA targets on the upstream repository")
    if release:
        reason = "Complete release qualification"
    elif explicit:
        reason = "Explicit CPU and CUDA request"
    elif not changes:
        reason = "Unknown change range"
    elif not code:
        reason = "Unbundled documentation"
    elif isolated:
        reason = "Application and portable consumers"
    else:
        reason = "Shared code or build inputs"
    selected = {}
    for name, config in targets.items():
        cuda = name != "portable"
        if not (gpu if cuda else code):
            continue
        selected[name] = {
            "build": config,
            "source": "snapshot" if cuda else "sdist",
            "suites": select_suites(
                name,
                hosts=full,
                compiled=gpu and not cuda,
                kernels=tuple(config.get("kernels", ())),
            ),
            "install": ["ubuntu-22.04"]
            + (["windows-2022", "macos-15"] if full and not cuda else []),
            "clients": (
                ["cuda-api", "lammps", "water"]
                if cuda
                else ["c", "cpu-api", "lammps", "ipi", "mpi-client", "water"]
            )
            if full
            else [],
            "mpi": full,
        }
    development = []
    if full:
        development.append("native-cpu")
    if gpu:
        development.append("cuda-wide")
    for name in development:
        selected[name] = {
            "source": "snapshot",
            "suites": select_suites(name),
            "install": [],
            "clients": [],
            "mpi": False,
        }
    runners = runners or {}
    pools = _runner_pools(runners) if gpu else {}
    for name, target in selected.items():
        # Both the wide build and portable Inductor tests use the cu130 Torch wheel.
        cuda_target = "cu130" if name in ("cuda-wide", "portable") else name
        label = runners.get(f"{cuda_target.upper()}_RUNNER_LABEL", "").strip()
        extra = [label] if label else []
        if name == "cuda-wide":
            wide = runners.get("CUDA_WIDE_RUNNER_LABEL", "").strip()
            if wide and wide != label:
                extra.append(wide)
        target["runners"] = {
            suite: ["ubuntu-22.04"]
            if spec["resource"] == "cpu"
            else pools[spec["resource"]] + extra
            for suite, spec in target["suites"].items()
        }
        consumers = [f"install-{platform}" for platform in target["install"]]
        if name == "portable" and full:
            consumers.append("source-arm64")
        if target["mpi"]:
            consumers.append("mpi")
        if target["clients"]:
            consumers.append("sdk")
        target["api_groups"] = (
            list(API_GROUPS) if "cpu-api" in target["clients"] else []
        )
        target["lammps_groups"] = (
            list(_lammps_groups(name)) if "lammps" in target["clients"] else []
        )
        consumers.extend(target["clients"])
        producers = {
            f"freeze-{group}"
            for client in target["clients"]
            for group in program_groups(client, name)
        }
        consumers.extend(sorted(producers))
        target["consumers"] = consumers
    event = event.copy()
    slots = {
        resource: int(event.pop(f"{resource}_slots", "") or 1)
        for resource in ("cpu", "gpu")
    }
    for resource, count in slots.items():
        if count < 1:
            raise ValueError(f"Expected at least one {resource} slot, got {count}")
    return {
        **event,
        "slots": slots,
        "development": development,
        "reason": reason,
        "release": release,
        "targets": selected,
        "checks": {
            "build_docs": True,
            "build_sdist": code,
            "test_source": full,
            "test_leaks": full,
            "validate_native_cpu": "native-cpu" in development,
            "validate_cuda_wide": "cuda-wide" in development,
            "validate_portable": code,
            "validate_cu126": "cu126" in selected,
            "validate_cu130": "cu130" in selected,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    revision, tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD", "HEAD^{tree}"], text=True
    ).splitlines()
    if revision != os.environ.get("GITHUB_SHA", revision):
        raise ValueError("The checkout differs from the requested candidate")
    event = {
        "name": os.environ.get("GITHUB_EVENT_NAME", "local"),
        "ref": os.environ.get("GITHUB_REF", ""),
        "repository": os.environ.get("GITHUB_REPOSITORY", ""),
        "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
        "label": os.environ.get("REQUEST_LABEL", ""),
        "cpu_slots": os.environ.get("CPU_TEST_SLOTS", ""),
        "gpu_slots": os.environ.get("GPU_TEST_SLOTS", ""),
        "revision": revision,
        "tree": tree,
        "version": Path("VERSION").read_text().strip(),
    }
    targets = tomllib.loads(Path("tools/release/targets.toml").read_text())
    plan = select_checks(
        event, changed_paths(args.base, revision), targets, runners=os.environ
    )
    if plan["release"] and event["ref"] != f"refs/tags/v{event['version']}":
        raise ValueError("Release tag does not match VERSION")
    serialized = json.dumps(plan, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)
    if "GITHUB_OUTPUT" in os.environ:
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
            scope = "-".join(sorted(plan["targets"]))
            stream.write(f"timing_scope=timings-{scope}-run-\n")
            stream.write(f"digest={digest(plan)}\n")
            stream.write(f"checks={json.dumps(plan['checks'])}\n")
            stream.write(f"release={json.dumps(plan['release'])}\n")
            portable = plan["targets"].get("portable")
            sdk = bool(portable and portable["clients"])
            stream.write(f"portable_sdk={json.dumps(sdk)}\n")


if __name__ == "__main__":
    main()
