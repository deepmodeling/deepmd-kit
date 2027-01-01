# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select consumers of a single source snapshot before collecting tests."""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import (
    Path,
)
from typing import (
    Any,
)

from tools.ci.programs import (
    API_GROUPS,
)
from tools.ci.verify import (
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


def _suites(name: str, *, hosts: bool = False) -> dict[str, dict]:
    """Assign every test file to an installed environment before collection."""
    common = []
    dedicated = {
        key: []
        for key in ("distributed", "nvalchemi", "dpa_adapt", "ipi", "lammps", "mpi")
    }
    for path in sorted(Path("tests").rglob("test_*.py")):
        file = path.as_posix()
        if path.parts[1] not in ("integration", "python"):
            raise ValueError(f"Test file outside the declared roots: {file}")
        group = path.parts[2] if path.parts[1] == "integration" else "python"
        if group in dedicated:
            dedicated[group].append(file)
        elif file == "tests/integration/packaging/test_neighbor_search.py":
            dedicated["nvalchemi"].append(file)
        elif group != "ci" or name == "portable":
            common.append(file)

    cuda = name not in ("portable", "native-cpu")
    excluded = ["windows_ci"]
    excluded += ["cpu_ci", "native_cpu_ci"] if cuda else ["cuda_ci", "cuda_default_ci"]
    science = {
        "resource": "gpu" if cuda else "cpu",
        "paths": common,
        "required": [],
    }
    suites = {"scientific": science}
    if name == "native-cpu":
        science["paths"] += dedicated["nvalchemi"]
        science["include_markers"] = ["native_ci", "native_cpu_ci"]
        return suites
    if name == "cuda-wide":
        science["exclude_markers"] = [*excluded, "cuda_default_ci"]
        science["required"] = [
            "tests/python/execution/kernels/dpa4c/test_selection.py::"
            f"test_operator_rejects_invalid_launch_inputs[cuda-{width}]"
            for width in (8, 64)
        ]
        return suites

    distributed = {
        "resource": "nccl" if cuda else "cpu",
        "paths": dedicated["distributed"],
        "exclude_markers": excluded,
        "required": [
            "tests/integration/distributed/test_training_ddp.py::test_ddp_multitask_gradient"
        ],
    }
    suites["distributed"] = distributed
    if cuda:
        science["include_markers"] = ["cuda_default_ci"]
        science["required"] = [
            "tests/python/models/composition/test_dpa4c_zbl_bridging.py::TestCompressedDPA4CZBLBridging::test_automatic_compact_export[64]",
            "tests/integration/packaging/test_cuda_checkpoint.py::test_cuda_checkpoint_workflow",
            "tests/integration/packaging/test_cuda_execution.py::test_cuda_force_training_and_prediction",
            "tests/python/execution/kernels/dpa4c/test_selection.py::test_selective_compilation_preset_union_and_fallback[presets]",
            "tests/python/execution/kernels/test_so2_value_train.py::test_unsupported_value_dtypes_are_rejected[fp64]",
        ]
        distributed["required"].append(
            "tests/integration/distributed/test_nvalchemi.py::test_repartitioned_frames_match_single_domain"
        )
        suites["neighbors"] = {
            "resource": "gpu",
            "paths": dedicated["nvalchemi"],
            "exclude_markers": excluded,
            "required": [
                "tests/integration/packaging/test_neighbor_search.py::test_periodic_neighbor_search"
            ],
        }
    else:
        science["exclude_markers"] = [*excluded, "native_ci", "native_cpu_ci"]
        science["required"] = [
            "tests/integration/workflows/test_entrypoint.py::test_train_and_resume_from_prefix"
        ]
        suites["applications"] = {
            "resource": "cpu",
            "paths": dedicated["dpa_adapt"],
            "exclude_markers": excluded,
            "required": [],
        }
    if hosts:
        mpi = "tests/integration/mpi/test_border_exchange.py::"
        suites["mpi"] = {
            "resource": "gpu" if cuda else "cpu",
            "paths": dedicated["mpi"],
            "include_markers": ["mpi_cuda" if cuda else "mpi_cpu"],
            "required": [
                mpi + f"test_relay_and_repeated_images[{transport}]"
                for transport in ("cuda", "nccl")
            ]
            if cuda
            else [
                mpi + "test_relay_and_repeated_images[cpu]",
                mpi + "test_feature_pullback_after_migration",
                mpi + "test_reject_inconsistent_rounds_before_transfer",
            ],
        }
        communication = "tests/integration/lammps/mpi/test_comm_style.py::"
        migration = "cuda" if cuda else "host"
        suites["lammps"] = {
            "resource": "kokkos" if cuda else "cpu",
            "paths": dedicated["lammps"],
            "exclude_markers": excluded if cuda else [*excluded, "kokkos"],
            "required": [communication + f"test_domain_migration[{migration}]"],
        }
        if not cuda:
            suites["lammps"]["required"].append(communication + "test_first_atom_type")
            suites["ipi"] = {
                "resource": "cpu",
                "paths": dedicated["ipi"],
                "required": [
                    "tests/integration/ipi/test_driver_numeric.py::test_interleaved_replicas"
                ],
            }
    return suites


def program_groups(client: str, target: str) -> tuple[str, ...]:
    """Return the disjoint deployment artifacts consumed by one installed client."""
    if client == "lammps":
        return (
            ("lammps", "domain", "trained", *API_GROUPS)
            if target == "portable"
            else ("lammps",)
        )
    return {
        "c": ("trained",),
        "ipi": ("trained",),
        "mpi-client": ("domain",),
        "cpu-api": tuple(API_GROUPS),
    }.get(client, ())


def select_checks(
    event: dict[str, str], changes: list[str] | None, targets: dict[str, dict[str, Any]]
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
            "suites": _suites(name, hosts=full),
            "install": ["ubuntu-22.04"]
            + (["windows-2022", "macos-15"] if full and not cuda else []),
            "clients": (
                ["cuda-api", "lammps", "water"]
                if cuda
                else ["c", "cpu-api", "lammps", "ipi", "mpi-client", "water"]
            )
            if full
            else [],
            "compiled": gpu and not cuda,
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
            "suites": _suites(name),
            "install": [],
            "clients": [],
            "compiled": False,
            "mpi": False,
        }
    for name, target in selected.items():
        consumers = [f"install-{platform}" for platform in target["install"]]
        if name == "portable" and full:
            consumers.append("source-arm64")
        if target["compiled"]:
            consumers.append("compiled")
        if target["mpi"]:
            consumers.append("mpi")
        if target["clients"]:
            consumers.append("sdk")
        target["api_groups"] = (
            list(API_GROUPS) if "cpu-api" in target["clients"] else []
        )
        consumers.extend(target["clients"])
        producers = {
            f"freeze-{group}"
            for client in target["clients"]
            for group in program_groups(client, name)
        }
        consumers.extend(sorted(producers))
        target["consumers"] = consumers
    for resource in ("cpu", "gpu"):
        consumers = [
            target
            for target in selected.values()
            if target["suites"]["scientific"]["resource"] == resource
        ]
        if not consumers:
            continue
        slots = int(event.get(f"{resource}_slots") or 1)
        if slots < 1:
            raise ValueError(f"Expected at least one {resource} slot, got {slots}")
        # Runner pools reserve multi-device jobs separately. Divide the remaining
        # slots across concurrent scientific suites before considering fan-out.
        for index, consumer in enumerate(consumers):
            consumer["slots"] = max(1, (slots + index) // len(consumers))
    return {
        **event,
        "development": development,
        "reason": reason,
        "release": release,
        "targets": selected,
        "checks": {
            "build_docs": not isolated or full,
            "check_sources": code,
            "build_sdist": code,
            "test_source": full,
            "test_leaks": full,
            "validate_development": bool(development),
            "validate_portable": code,
            "validate_cuda": gpu,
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
    plan = select_checks(event, changed_paths(args.base, revision), targets)
    if plan["release"] and event["ref"] != f"refs/tags/v{event['version']}":
        raise ValueError("Release tag does not match VERSION")
    serialized = json.dumps(plan, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)
    if "GITHUB_OUTPUT" in os.environ:
        cuda = [
            name for name in targets if name != "portable" and name in plan["targets"]
        ]
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
            stream.write(f"digest={digest(plan)}\n")
            stream.write(f"checks={json.dumps(plan['checks'])}\n")
            stream.write(f"cuda_targets={json.dumps(cuda)}\n")
            stream.write(f"development={json.dumps(plan['development'])}\n")
            stream.write(f"release={json.dumps(plan['release'])}\n")
            portable = plan["targets"].get("portable")
            sdk = bool(portable and portable["clients"])
            stream.write(f"portable_sdk={json.dumps(sdk)}\n")


if __name__ == "__main__":
    main()
